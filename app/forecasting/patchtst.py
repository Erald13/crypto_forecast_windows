"""
PatchTST encoder for sequence-to-sequence limits (PyTorch, CPU).

Input: recent candles of close and the chosen features. Each channel is cut into patches
and passes through the same Transformer encoder. A small head joins both channels
and outputs all future candles at once, as quantiles or as a Gaussian.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from app import progress

VOL_WINDOW = 100
D_MODEL, N_HEADS, N_LAYERS, DROPOUT = 64, 4, 3, 0.2
STRIDE, BATCH, MAX_EPOCHS, PATIENCE = 1, 128, 20, 4
LEARNING_RATE, WEIGHT_DECAY, VALIDATION_SHARE = 5e-4, 1e-2, 0.15
RETRAIN_EPOCHS, RETRAIN_RATE = 3, 1e-4
COVERAGE = 0.95
HEAT_LEVELS = (80, 50, 20)

_coverages = [COVERAGE] + [v / 100 for v in HEAT_LEVELS] + [0.0]
LEVELS = np.unique(np.round([(1 + s * c) / 2 for c in _coverages for s in (-1, 1)], 6))
Q = len(LEVELS)
Z = np.array([NormalDist().inv_cdf(p) for p in LEVELS])


class PatchTST(nn.Module):
    def __init__(self, output, cfg):
        super().__init__()
        self.output = output                      # "quantile" or "gaussian"
        self.width = Q if output == "quantile" else 2
        seq, self.horizon = cfg["seq"], cfg["horizon"]
        self.patch = 16 if seq >= 32 else max(4, seq // 2)
        self.step = self.patch // 2
        self.pad = -(seq - self.patch) % self.step     # so a patch ends on the newest candle
        self.patches = (seq + self.pad - self.patch) // self.step + 1
        channels = 1 + len(cfg["features"])
        self.embed = nn.Linear(self.patch, D_MODEL)
        self.position = nn.Parameter(0.02 * torch.randn(self.patches, D_MODEL))
        layer = nn.TransformerEncoderLayer(
            D_MODEL, N_HEADS, 2 * D_MODEL, DROPOUT, activation="gelu",
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)
        self.reduce = nn.Linear(D_MODEL, 8)
        self.hidden = nn.Linear(channels * self.patches * 8, 128)
        self.head = nn.Linear(128, self.horizon * self.width)

    def forward(self, x):                         # x: (batch, channels, input length)
        batch = len(x)
        x = F.pad(x, (self.pad, 0), mode="replicate")
        patches = x.unfold(-1, self.patch, self.step).reshape(-1, self.patches, self.patch)
        h = self.encoder(self.embed(patches) + self.position)
        h = F.gelu(self.reduce(h)).reshape(batch, -1)
        out = self.head(F.gelu(self.hidden(h))).view(batch, self.horizon, self.width)
        if self.output == "quantile":             # positive gaps: bands cannot cross
            gaps = F.softplus(out[..., 1:])
            return torch.cumsum(torch.cat([out[..., :1], gaps], dim=-1), dim=-1)
        return torch.stack([out[..., 0], F.softplus(out[..., 1]) + 1e-3], dim=-1)


def _loss(model, pred, y):
    if model.output == "gaussian":
        mean, std = pred[..., 0], pred[..., 1]
        return (torch.log(std) + 0.5 * ((y - mean) / std) ** 2).mean()
    levels = torch.as_tensor(LEVELS, dtype=torch.float32)
    error = y.unsqueeze(-1) - pred
    return torch.maximum(levels * error, (levels - 1) * error).mean()


class PatchTSTModel:
    def __init__(self, df, output, cfg):
        self.output, self.cfg = output, cfg
        self.seq, self.horizon = cfg["seq"], cfg["horizon"]
        h = self.horizon
        self.up_steps = [max(h // 5 - 1, 0), max(h // 2 - 1, 0), h - 1]
        self.first = max(self.seq, VOL_WINDOW) - 1
        self.close = df["close"].to_numpy(float)
        lc = np.log(self.close)
        self.vol = pd.Series(lc).diff().rolling(VOL_WINDOW - 1).std().to_numpy() + 1e-8
        self.lc = torch.from_numpy(lc)
        self.extra = torch.tensor(df[cfg["features"]].to_numpy().T, dtype=torch.float32)
        self.scale = np.sqrt(np.arange(1, self.horizon + 1))

    def _inputs(self, rows):
        start = torch.as_tensor(rows - (self.seq - 1))
        price = self.lc.unfold(0, self.seq, 1)[start] - self.lc[torch.as_tensor(rows)][:, None]
        price = price / torch.from_numpy(self.vol[rows] * np.sqrt(self.seq))[:, None]
        extra = self.extra.unfold(1, self.seq, 1)[:, start].permute(1, 0, 2)
        return torch.cat([price.float()[:, None], extra], dim=1)

    def _targets(self, rows):
        t = torch.as_tensor(rows)
        change = self.lc.unfold(0, self.horizon, 1)[t + 1] - self.lc[t][:, None]
        return (change / torch.from_numpy(self.vol[rows][:, None] * self.scale)).float()

    def restore(self, state):
        model = PatchTST(self.output, self.cfg)
        model.load_state_dict(state)
        return model.eval()

    def retrain(self, end, state):
        """Continue from saved weights on every complete case, including the newest."""
        torch.manual_seed(0)
        rows = np.arange(self.first, end - self.horizon + 1, STRIDE)
        model = self.restore(state).train()
        optimizer = torch.optim.AdamW(model.parameters(), RETRAIN_RATE,
                                      weight_decay=WEIGHT_DECAY)
        rng = np.random.default_rng(0)
        for epoch in range(1, RETRAIN_EPOCHS + 1):
            order = rng.permutation(rows)
            batches = range(0, len(order), BATCH)
            for number, start in enumerate(batches, 1):
                progress.report(f"retraining epoch {epoch}/{RETRAIN_EPOCHS} "
                                f"batch {number}/{len(batches)}")
                batch = order[start:start + BATCH]
                optimizer.zero_grad()
                _loss(model, model(self._inputs(batch)), self._targets(batch)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        return model.eval()

    def fit(self, end):
        """Train only on cases whose full target was complete at `end`."""
        torch.manual_seed(0)
        rows = np.arange(self.first, end - self.horizon + 1, STRIDE)
        valid = rows[int(len(rows) * (1 - VALIDATION_SHARE)):]
        train = rows[rows <= valid[0] - self.horizon]          # gap: no shared futures

        model = PatchTST(self.output, self.cfg)
        sample = self._targets(train)
        with torch.no_grad():                             # start from the training spread
            model.head.weight.zero_()
            if self.output == "quantile":
                base = torch.quantile(sample, torch.tensor(LEVELS, dtype=torch.float32), dim=0).T
                gaps = torch.diff(base, dim=1).clamp_min(1e-3)
                bias = torch.cat([base[:, :1], torch.log(torch.expm1(gaps))], dim=1)
            else:
                std = (sample.std(dim=0) - 1e-3).clamp_min(1e-3)
                bias = torch.stack([sample.mean(dim=0), torch.log(torch.expm1(std))], dim=1)
            model.head.bias.copy_(bias.reshape(-1))

        optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE,
                                      weight_decay=WEIGHT_DECAY)
        rng = np.random.default_rng(0)
        best_loss, best, waited = float("inf"), None, 0
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            order = rng.permutation(train)
            batches = range(0, len(order), BATCH)
            for number, start in enumerate(batches, 1):
                progress.report(f"{progress.stage} epoch {epoch}/{MAX_EPOCHS} "
                                f"batch {number}/{len(batches)}")
                batch = order[start:start + BATCH]
                optimizer.zero_grad()
                _loss(model, model(self._inputs(batch)), self._targets(batch)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            total = 0.0
            with torch.no_grad():
                for start in range(0, len(valid), BATCH):
                    batch = valid[start:start + BATCH]
                    pred = model(self._inputs(batch))
                    total += _loss(model, pred, self._targets(batch)).item() * len(batch)
            if total / len(valid) < best_loss:
                best_loss, waited = total / len(valid), 0
                best = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
                if waited >= PATIENCE:
                    break
        if best is None:
            raise RuntimeError("Training failed: the validation loss was never finite.")
        model.load_state_dict(best)
        return model.eval()

    def _predict(self, model, t):
        with torch.no_grad():
            return model(self._inputs(np.array([t])))[0].numpy().astype(float)

    def up_probability(self, model, t):
        pred = self._predict(model, t)
        if self.output == "gaussian":
            return np.array([NormalDist().cdf(pred[s, 0] / pred[s, 1]) for s in self.up_steps])
        return np.array([1 - np.interp(0.0, pred[s], LEVELS) for s in self.up_steps])

    def limits(self, model, t, coverage=COVERAGE):
        """(LCL, UCL) price arrays for each target candle after t."""
        pred = self._predict(model, t)
        if self.output == "gaussian":
            pred = pred[:, :1] + pred[:, 1:] * Z
        low = int(np.argmin(np.abs(LEVELS - (1 - coverage) / 2)))
        band = np.stack([pred[:, low], pred[:, Q - 1 - low]]) * self.scale
        return tuple(self.close[t] * np.exp(band * self.vol[t]))


def evaluate(model, test_start, fitted=None):
    """Share of tested closes inside the limits, on non-overlapping paths."""
    progress.stage = "test model"
    if fitted is None:
        fitted = model.fit(test_start)
    inside, guesses, actual = [], [], []
    for t in range(test_start, len(model.close) - model.horizon, model.horizon):
        path = model.close[t + 1:t + model.horizon + 1]
        lcl, ucl = model.limits(fitted, t)
        inside.append(np.mean((path >= lcl) & (path <= ucl)))
        guesses.append(model.up_probability(fitted, t) > 0.5)
        actual.append(path[model.up_steps] > model.close[t])
    actual = np.array(actual)
    correct = 100 * np.mean(np.array(guesses) == actual, axis=0)
    share_up = 100 * actual.mean(axis=0)
    common = np.maximum(share_up, 100 - share_up)
    return {"points": float(100 * np.mean(inside)), "tests": len(inside),
            "direction": list(zip(correct.tolist(), common.tolist()))}