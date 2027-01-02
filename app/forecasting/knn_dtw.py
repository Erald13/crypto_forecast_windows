"""
k-nearest-neighbour forecasting with Dynamic Time Warping (kNN-DTW).

The current input window (close path + features) is compared with past windows using DTW,
which allows similar shapes to be a few steps early or late. The limits are percentiles
of what happened after the nearest windows.

Neighbours must be at least max(input, target) candles apart, so one event counts once.
Settings:
  knn_k       number of separate neighbours to use (FAISS+DTW has its own, faiss_k)
  min_occ     fewer separate neighbours than this -> general spread of all outcomes
              (shared with the other models)
"""
import numpy as np

from app import progress
from app.forecasting.cluster import MIN_OCCURRENCES, OWN_BOUNDS, ClusterModel

DTW_POINTS = 48          # each window is averaged down to at most this many steps
BAND_SHARE = 0.1         # warping allowed, as a share of the window (Sakoe-Chiba band)
MAX_CANDIDATES = 4000    # past windows kept; limits running time and saved file size
DECIMALS = 5             # rounding in saved models


def dtw_distances(query, candidates, band):
    """
    Squared DTW distance from one window to many at once.

    query       (steps, channels)
    candidates  (count, steps, channels)
    Returns     (count,)
    """
    count, steps, _ = candidates.shape
    previous = np.full((steps + 1, count), np.inf)
    previous[0] = 0.0
    for i in range(1, steps + 1):
        current = np.full((steps + 1, count), np.inf)
        first, last = max(1, i - band), min(steps, i + band)
        cost = ((candidates[:, first - 1:last] - query[i - 1]) ** 2).sum(axis=2).T
        for offset, j in enumerate(range(first, last + 1)):
            best = np.minimum(np.minimum(previous[j], previous[j - 1]), current[j - 1])
            current[j] = cost[offset] + best
        previous = current
    return previous[steps]


class Neighbours:
    """The fitted model: past windows, what followed them, and the general spread."""

    def __init__(self, windows, outcomes, positions, base):
        self.windows = np.asarray(windows, dtype=float)        # (count, steps, channels)
        self.outcomes = np.asarray(outcomes, dtype=float)      # (count, horizon)
        self.positions = np.asarray(positions, dtype=int)      # candle number of each window
        self.base = np.asarray(base, dtype=float)              # (levels, horizon)

    def state_dict(self):
        return {"windows": np.round(self.windows, DECIMALS).tolist(),
                "outcomes": np.round(self.outcomes, DECIMALS).tolist(),
                "positions": self.positions.tolist(),
                "base": self.base.tolist()}


class KnnDtwModel(ClusterModel):
    """
    Same data preparation, targets, limits and testing as ClusterModel; only the way
    similar past cases are found is different.
    """

    stride_divisor = 2                  # one past window every input length / this
    max_candidates = MAX_CANDIDATES
    k_setting = "knn_k"                  # settings entry holding the neighbour count

    def __init__(self, df, output, cfg):
        super().__init__(df, output, cfg)
        # Settings and models saved before this entry existed used own_bounds.
        self.k = cfg.get(self.k_setting, cfg.get("own_bounds", OWN_BOUNDS))
        self.minimum = cfg.get("min_occ", MIN_OCCURRENCES)
        self.points = min(DTW_POINTS, self.seq)
        self.band = max(1, int(round(self.points * BAND_SHARE)))
        # Stride typed in Settings (None = automatic). Named apart from self.stride,
        # which ClusterModel already sets to its own default.
        self.manual_stride = cfg.get("stride") or None
        self._last = None          # (fitted, t, result): one search serves several calls

    def _window(self, t):
        """One window as a short multi-channel sequence, shape (points, channels)."""
        start = t - self.seq + 1
        parts = [self.extra[start:t + 1]]
        if self.use_close:
            price = (self.lc[start:t + 1] - self.lc[t]) / (self.vol[t] * np.sqrt(self.seq))
            parts.insert(0, price[:, None])
        window = np.column_stack(parts)
        return np.array([part.mean(axis=0) for part in np.array_split(window, self.points)])

    def fit(self, end):
        """Keep only cases whose full outcome was complete at `end`."""
        progress.report(f"{progress.stage}: building windows")
        last = end - self.horizon
        if self.manual_stride:                # candles between windows, set in Settings
            step = self.manual_stride
        else:
            step = max(1, self.seq // self.stride_divisor,
                       -(-(last - self.first + 1) // self.max_candidates))
        # Counted back from `last`, so the newest complete case is always included.
        rows = np.arange(last, self.first - 1, -step)[::-1]
        if len(rows) < 10:
            raise ValueError("Not enough history for these lengths. Choose an earlier 'From' date.")
        windows = np.array([self._window(t) for t in rows])
        outcomes = np.array([self._target(t) for t in rows])
        progress.check()
        return Neighbours(windows, outcomes, rows, self._spread(outcomes))

    def restore(self, state):
        fitted = Neighbours(**state)
        channels = self.extra.shape[1] + int(self.use_close)
        if fitted.windows.shape[1:] != (self.points, channels):
            raise ValueError("This kNN-DTW model does not match its settings. Train it again.")
        return fitted

    def _match(self, model, t):
        """Indices of the nearest separate windows, or None when there are too few."""
        if self._last is not None and self._last[0] is model and self._last[1] == t:
            return self._last[2]
        progress.check()
        distances = dtw_distances(self._window(t), model.windows, self.band)
        gap = max(self.seq, self.horizon)
        chosen = []
        taken = np.empty(0, dtype=int)
        for i in np.argsort(distances, kind="stable"):
            if np.all(np.abs(taken - model.positions[i]) >= gap):
                chosen.append(i)
                taken = np.append(taken, model.positions[i])
                if len(chosen) == self.k:
                    break
        result = np.array(chosen) if len(chosen) >= self.minimum else None
        self._last = (model, t, result)
        return result

    def _predict(self, model, t):
        """Scaled quantiles, shape (levels, horizon)."""
        found = self._match(model, t)
        if found is None:
            return model.base
        return self._spread(model.outcomes[found])

    def describe(self, model, t):
        found = self._match(model, t)
        if found is None:
            return (f"Fewer than {self.minimum} separate similar windows. "
                    "Showing the general spread.")
        higher = 100 * np.mean(model.outcomes[found, -1] > 0)
        return (f"Used the {len(found)} nearest past windows (DTW); "
                f"{higher:.0f}% ended higher.")