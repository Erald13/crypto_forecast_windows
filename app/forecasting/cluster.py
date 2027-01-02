"""
HDBSCAN clustering of input sequence windows.

Each window (close + features) is averaged into segments, reduced with PCA and clustered.
A pattern is stored only if it occurred at least MIN_OCCURRENCES separate times
(windows that do not overlap). Everything else is noise and is discarded.

With OWN_BOUNDS or more occurrences, the band is the pattern's own percentiles. With fewer,
it starts from the spread of all training outcomes and the pattern changes it:
  outcomes agree on direction  -> narrower (more so when the match is closer)
  outcomes disagree            -> wider

The stride is the number of candles between training windows. Settings can set it ("stride");
when it is not set, the default is seq // 2, as before.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd

from app import progress

VOL_WINDOW = 100
USE_CLOSE = True               # False: leave the close-price path out of the windows
MIN_CLUSTER_SIZE = 3            # HDBSCAN clustering
MIN_OCCURRENCES = 10            # default: fewer separate occurrences are not stored
OWN_BOUNDS = 40                 # default: from this many, bounds come from the pattern
SEGMENTS, COMPONENTS = 8, 10
NARROW, WIDEN = 0.4, 0.3        # strongest narrowing and widening of the band
COVERAGE = 0.95
HEAT_LEVELS = (80, 50, 20)

_coverages = [COVERAGE] + [v / 100 for v in HEAT_LEVELS] + [0.0]
LEVELS = np.unique(np.round([(1 + s * c) / 2 for c in _coverages for s in (-1, 1)], 6))
Q = len(LEVELS)
Z = np.array([NormalDist().inv_cdf(p) for p in LEVELS])


class Patterns:
    """The fitted model: repeated patterns only, plus the general spread."""
    KEYS = ("mean", "basis", "base", "middle", "centroids", "radius", "count", "center", "p_up", "bounds")

    def __init__(self, **arrays):
        for key in self.KEYS:
            setattr(self, key, np.asarray(arrays[key], dtype=float))

    def state_dict(self):
        return {key: getattr(self, key).tolist() for key in self.KEYS}


class ClusterModel:
    def __init__(self, df, output, cfg):
        self.output, self.cfg = output, cfg
        self.seq, self.horizon = cfg["seq"], cfg["horizon"]
        self.min_occurrences = cfg.get("min_occ", MIN_OCCURRENCES)
        self.own_bounds = cfg.get("own_bounds", OWN_BOUNDS)
        self.use_close = cfg.get("use_close", USE_CLOSE)
        # Candles between training windows. None or 0 in Settings means the default.
        self.stride = cfg.get("stride") or max(1, self.seq // 2)
        h = self.horizon
        self.up_steps = [max(h // 5 - 1, 0), max(h // 2 - 1, 0), h - 1]
        self.first = max(self.seq, VOL_WINDOW) - 1
        self.close = df["close"].to_numpy(float)
        self.lc = np.log(self.close)
        self.vol = pd.Series(self.lc).diff().rolling(VOL_WINDOW - 1).std().to_numpy() + 1e-8
        self.extra = df[cfg["features"]].to_numpy(float)
        self.scale = np.sqrt(np.arange(1, h + 1))

    def _window(self, t):
        """One window as segment averages of every channel."""
        start = t - self.seq + 1
        parts = [self.extra[start:t + 1]]
        if self.use_close:
            price = (self.lc[start:t + 1] - self.lc[t]) / (self.vol[t] * np.sqrt(self.seq))
            parts.insert(0, price[:, None])
        window = np.column_stack(parts)
        return np.concatenate([part.mean(axis=0) for part in np.array_split(window, SEGMENTS)])

    def _target(self, t):
        change = self.lc[t + 1:t + self.horizon + 1] - self.lc[t]
        return change / (self.vol[t] * self.scale)

    def fit(self, end):
        """Use only cases whose full outcome was complete at `end`."""
        progress.report(f"{progress.stage}: building windows")
        rows = np.arange(self.first, end - self.horizon + 1, self.stride)
        if len(rows) < 10:
            raise ValueError("Not enough history for these lengths. Choose an earlier 'From' date.")
        x = np.array([self._window(t) for t in rows])
        y = np.array([self._target(t) for t in rows])
        mean = x.mean(axis=0)
        basis = np.linalg.svd(x - mean, full_matrices=False)[2][:COMPONENTS]
        points = (x - mean) @ basis.T

        progress.report(f"{progress.stage}: clustering {len(rows):,} windows")
        # Imported here: numba compiles on first use, so the window can open first.
        from fast_hdbscan import HDBSCAN
        labels = HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=2,
                         cluster_selection_method="leaf").fit_predict(points)
        progress.check()

        gap = max(self.seq, self.horizon)       # neighbouring windows are the same event
        centroids, radius, count, center, p_up, bounds = [], [], [], [], [], []
        for label in range(labels.max() + 1):
            keep = []
            for i in np.flatnonzero(labels == label):
                if not keep or rows[i] - rows[keep[-1]] >= gap:
                    keep.append(i)
            if len(keep) < self.min_occurrences:     # happened too few times: noise
                continue
            middle = points[keep].mean(axis=0)
            centroids.append(middle)
            radius.append(np.linalg.norm(points[keep] - middle, axis=1).max() + 1e-6)
            count.append(len(keep))
            outcomes = y[keep]
            center.append(outcomes.mean(axis=0) if self.output == "gaussian"
                          else np.median(outcomes, axis=0))
            p_up.append((outcomes > 0).mean(axis=0))
            bounds.append(self._spread(outcomes))     # used only from OWN_BOUNDS up

        middle = y.mean(axis=0) if self.output == "gaussian" else np.median(y, axis=0)
        base = self._spread(y)
        return Patterns(mean=mean, basis=basis, base=base, middle=middle,
                        centroids=centroids, radius=radius, count=count,
                        center=center, p_up=p_up, bounds=bounds)

    def _spread(self, outcomes):
        """Quantiles of these outcomes, shape (levels, horizon)."""
        if self.output == "gaussian":
            return outcomes.mean(axis=0) + Z[:, None] * outcomes.std(axis=0)
        return np.quantile(outcomes, LEVELS, axis=0)

    def restore(self, state):
        return Patterns(**state)

    def retrain(self, end, state):
        """Clustering cannot continue from weights, so it is rebuilt on all current data."""
        progress.stage = "retraining"
        return self.fit(end)

    def _match(self, model, t):
        """(index, closeness 0.5-1) of the nearest pattern covering this window, or None."""
        if not len(model.count):
            return None
        point = (self._window(t) - model.mean) @ model.basis.T
        ratio = np.linalg.norm(model.centroids - point, axis=1) / model.radius
        best = int(np.argmin(ratio))
        return (best, 1 - ratio[best] / 2) if ratio[best] <= 1 else None

    def _predict(self, model, t):
        """Scaled quantiles, shape (levels, horizon)."""
        found = self._match(model, t)
        if found is None:
            return model.base
        i, closeness = found
        if model.count[i] >= self.own_bounds:
            return model.bounds[i]
        evidence = model.count[i] / (model.count[i] + MIN_CLUSTER_SIZE)
        agree = np.abs(2 * model.p_up[i] - 1)          # 0 = split, 1 = all one direction
        width = 1 + evidence * (WIDEN * (1 - agree) - NARROW * agree * closeness)
        shift = evidence * agree * closeness * (model.center[i] - model.middle)
        return model.middle + shift + (model.base - model.middle) * width

    def describe(self, model, t):
        found = self._match(model, t)
        if found is None:
            return (f"No repeated pattern matches now ({len(model.count)} stored). "
                    "Showing the general spread.")
        i = found[0]
        return (f"Matched a pattern seen {int(model.count[i])} times; "
                f"{100 * model.p_up[i][-1]:.0f}% ended higher. Band from "
                + ("this pattern." if model.count[i] >= self.own_bounds
                   else "the general spread, adjusted."))

    def up_probability(self, model, t):
        pred = self._predict(model, t)
        return np.array([1 - np.interp(0.0, pred[:, s], LEVELS) for s in self.up_steps])

    def up_curve(self, model, t):
        """Probability of ending above the last close, at every target candle. Shape (horizon,)."""
        pred = self._predict(model, t)
        return np.array([1 - np.interp(0.0, pred[:, s], LEVELS) for s in range(pred.shape[1])])

    def limits(self, model, t, coverage=COVERAGE):
        """(LCL, UCL) price arrays for each target candle after t."""
        pred = self._predict(model, t)
        low = int(np.argmin(np.abs(LEVELS - (1 - coverage) / 2)))
        band = np.stack([pred[low], pred[Q - 1 - low]]) * self.scale
        return tuple(self.close[t] * np.exp(band * self.vol[t]))


def evaluate(model, test_start, fitted=None):
    """Share of tested closes inside the limits, on non-overlapping paths."""
    progress.stage = "test model"
    if fitted is None:
        fitted = model.fit(test_start)
    inside, guesses, actual = [], [], []
    tests = range(test_start, len(model.close) - model.horizon, model.horizon)
    try:
        for number, t in enumerate(tests, 1):
            progress.step = f"{number}/{len(tests)}"
            progress.report(f"testing {progress.step}")
            path = model.close[t + 1:t + model.horizon + 1]
            lcl, ucl = model.limits(fitted, t)
            inside.append(np.mean((path >= lcl) & (path <= ucl)))
            guesses.append(model.up_probability(fitted, t) > 0.5)
            actual.append(path[model.up_steps] > model.close[t])
    finally:
        progress.step = ""                 # also after Stop or an error
    actual = np.array(actual)
    correct = 100 * np.mean(np.array(guesses) == actual, axis=0)
    share_up = 100 * actual.mean(axis=0)
    common = np.maximum(share_up, 100 - share_up)
    return {"points": float(100 * np.mean(inside)), "tests": len(inside),
            "direction": list(zip(correct.tolist(), common.tolist()))}