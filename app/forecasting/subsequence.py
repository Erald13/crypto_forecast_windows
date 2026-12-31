"""
UCR Suite and Matrix Profile forecasting: subsequence search on the close price.

Both compare the latest input window with the window ending on EVERY past candle, after
z-normalising each (mean 0, standard deviation 1), so only the shape counts. The limits
are percentiles of what followed the nearest separate windows.

  UCR Suite       DTW distance with squared distances, a cascade of lower bounds (LB_Kim,
                  LB_Keogh both ways), reordered early abandoning and early-abandoning DTW.
                  Windows are z-normalised once up front, as every query reuses them.
  Matrix Profile  z-normalised Euclidean distance from the latest window to all past
                  windows (its distance profile).

Only the close price is used; the feature toggles do not affect these two models.
The neighbour count is own_bounds; the minimum is min_occ.
"""
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from app import progress
from app.forecasting.knn_dtw import KnnDtwModel

UCR_BAND_SHARE = 0.05    # warping allowed, as a share of the input length
UCR_CHUNK = 2000         # windows searched between progress updates


@lru_cache(maxsize=1)
def _ucr_kernel():
    """Compiled UCR Suite scan. Built on first use, so numba does not slow the app's start."""
    from numba import njit

    @njit
    def scan(q, windows, order, q_up, q_low, c_up, c_low, band, limit, skip):
        """DTW distance of each window, or inf when it is above `limit` or skipped."""
        count, m = windows.shape
        out = np.full(count, np.inf)
        eq = np.zeros(m)                 # LB_Keogh terms: query envelope against data
        ec = np.zeros(m)                 # LB_Keogh terms: data envelope against query
        rest = np.zeros(m + 1)           # rest[i] = sum of the chosen terms from i on
        previous = np.zeros(m + 1)
        current = np.zeros(m + 1)
        for n in range(count):
            if skip[n]:
                continue
            c = windows[n]
            # 1. LB_Kim: every warping path matches the first points and the last points.
            if (q[0] - c[0]) ** 2 + (q[m - 1] - c[m - 1]) ** 2 > limit:
                continue
            # 2. LB_Keogh (EQ), largest query values first, stopping early.
            bound_eq = 0.0
            for i in order:
                eq[i] = max(c[i] - q_up[i], 0.0) ** 2 + max(q_low[i] - c[i], 0.0) ** 2
                bound_eq += eq[i]
                if bound_eq > limit:
                    break
            if bound_eq > limit:
                continue
            # 3. LB_Keogh (EC), with the roles of query and data reversed.
            bound_ec = 0.0
            for i in order:
                ec[i] = max(q[i] - c_up[n, i], 0.0) ** 2 + max(c_low[n, i] - q[i], 0.0) ** 2
                bound_ec += ec[i]
                if bound_ec > limit:
                    break
            if bound_ec > limit:
                continue
            # 4. DTW, abandoned once the path so far plus the remaining bound passes the limit.
            use_eq = bound_eq >= bound_ec
            rest[m] = 0.0
            for i in range(m - 1, -1, -1):
                rest[i] = rest[i + 1] + (eq[i] if use_eq else ec[i])
            reach = band if use_eq else 0     # EQ terms belong to data points, EC to query points
            previous[:] = np.inf
            previous[0] = 0.0
            abandoned = False
            for i in range(1, m + 1):
                current[:] = np.inf
                lowest = np.inf
                for j in range(max(1, i - band), min(m, i + band) + 1):
                    best = min(previous[j], previous[j - 1], current[j - 1])
                    current[j] = (q[i - 1] - c[j - 1]) ** 2 + best
                    lowest = min(lowest, current[j])
                if lowest + rest[min(m, i + reach)] > limit:
                    abandoned = True
                    break
                previous, current = current, previous
            if not abandoned and previous[m] <= limit:
                out[n] = previous[m]
        return out

    return scan


def _envelope(rows, band):
    """Upper and lower warping envelope of each row."""
    padded = np.pad(rows, ((0, 0), (band, band)), mode="edge")
    around = sliding_window_view(padded, 2 * band + 1, axis=1)
    return around.max(axis=2), around.min(axis=2)


class History:
    """The fitted model: past log closes, their volatility and the general spread."""

    def __init__(self, series, vol, base):
        self.series = np.asarray(series, dtype=float)
        self.vol = np.asarray(vol, dtype=float)
        self.base = np.asarray(base, dtype=float)      # (levels, horizon)
        # Filled by SubsequenceModel._index; not saved, because they are rebuilt from series.
        self.positions = self.windows = self.std = None

    def state_dict(self):
        return {"series": np.round(self.series, 8).tolist(),
                "vol": np.round(self.vol, 10).tolist(),
                "base": self.base.tolist()}


class SubsequenceModel(KnnDtwModel):
    """Shared by both models: every past candle is a candidate."""

    k_setting = "own_bounds"

    def _index(self, fitted):
        """Z-normalise every past window that has a complete outcome."""
        count = len(fitted.series) - self.horizon - self.seq + 1
        if count < 10:
            raise ValueError("Not enough history for these lengths. Choose an earlier 'From' date.")
        windows = sliding_window_view(fitted.series, self.seq)[:count]
        std = windows.std(axis=1)
        std[std < 1e-12] = 1.0                          # flat window: all zeros
        fitted.windows = (windows - windows.mean(axis=1)[:, None]) / std[:, None]
        fitted.std = std
        fitted.positions = np.arange(count) + self.seq - 1     # candle each window ends on
        return fitted

    def _outcomes(self, fitted, positions):
        """What followed the windows ending on these candles, in volatility units."""
        future = sliding_window_view(fitted.series[1:], self.horizon)[positions]
        change = future - fitted.series[positions, None]
        return change / (fitted.vol[positions, None] * self.scale)

    def fit(self, end):
        """Keep only data up to `end`, so every stored outcome was complete by then."""
        progress.report(f"{progress.stage}: indexing windows")
        start = self.first - self.seq + 1
        fitted = self._index(History(self.lc[start:end + 1],
                                     np.nan_to_num(self.vol[start:end + 1]), []))
        fitted.base = self._spread(self._outcomes(fitted, fitted.positions))
        return fitted

    def restore(self, state):
        return self._index(History(**state))

    def _query(self, t):
        window = self.lc[t - self.seq + 1:t + 1]
        std = window.std()
        return (window - window.mean()) / (std if std >= 1e-12 else 1.0)

    def _match(self, model, t):
        """Indices of the nearest separate windows, or None when there are too few."""
        if self._last is not None and self._last[0] is model and self._last[1] == t:
            return self._last[2]
        progress.check()
        chosen = self._nearest(model, self._query(t))
        result = np.array(chosen) if len(chosen) >= self.minimum else None
        self._last = (model, t, result)
        return result

    def _separate(self, model):
        """Returns (is_blocked, take) to keep chosen windows max(input, target) apart."""
        gap = max(self.seq, self.horizon)
        blocked = np.zeros(int(model.positions[-1]) + 1, dtype=bool)

        def is_blocked(i):
            return blocked[model.positions[i]]

        def take(i):
            at = model.positions[i]
            blocked[max(0, at - gap + 1):at + gap] = True

        return is_blocked, take

    def _predict(self, model, t):
        found = self._match(model, t)
        if found is None:
            return model.base
        return self._spread(self._outcomes(model, model.positions[found]))

    def describe(self, model, t):
        found = self._match(model, t)
        if found is None:
            return (f"Fewer than {self.minimum} separate similar windows. "
                    "Showing the general spread.")
        outcomes = self._outcomes(model, model.positions[found])
        higher = 100 * np.mean(outcomes[:, -1] > 0)
        return f"Used the {len(found)} nearest past shapes; {higher:.0f}% ended higher."


class UcrDtwModel(SubsequenceModel):
    """
    UCR Suite search. The suite finds one best match, so for k separate neighbours it is
    run with a distance limit that doubles until enough are found. The result is the same
    as sorting every DTW distance and taking the nearest separate windows.
    """

    def __init__(self, df, output, cfg):
        super().__init__(df, output, cfg)
        self.band = max(1, int(round(self.seq * UCR_BAND_SHARE)))

    def _index(self, fitted):
        fitted = super()._index(fitted)
        fitted.windows = np.ascontiguousarray(fitted.windows)
        fitted.upper, fitted.lower = _envelope(fitted.windows, self.band)
        return fitted

    def _nearest(self, model, query):
        first_use = _ucr_kernel.cache_info().currsize == 0
        if first_use:
            progress.report("compiling UCR Suite (first time only)")
        scan = _ucr_kernel()
        q_up, q_low = (edge[0] for edge in _envelope(query[None, :], self.band))
        order = np.argsort(-np.abs(query), kind="stable")
        is_blocked, take = self._separate(model)
        skip = np.zeros(len(model.windows), dtype=bool)
        chosen = []
        limit = 0.05 * self.seq
        total = len(model.windows)
        where = f"test {progress.step}" if progress.step else "forecast"
        round_number = 0
        while True:
            round_number += 1
            distances = np.full(total, np.inf)
            for start in range(0, total, UCR_CHUNK):
                part = slice(start, start + UCR_CHUNK)
                if first_use:          # keep the compiling message up during the first call
                    progress.check()
                    first_use = False
                else:                  # also lets Stop act between chunks
                    progress.report(f"{where} · round {round_number} · {100 * start // total}% · "
                                    f"{len(chosen)}/{self.k} found")
                distances[part] = scan(query, model.windows[part], order, q_up, q_low,
                                       model.upper[part], model.lower[part], self.band,
                                       limit, skip[part])
            found = np.flatnonzero(np.isfinite(distances))
            for i in found[np.argsort(distances[found], kind="stable")]:
                if not is_blocked(i):
                    chosen.append(i)
                    take(i)
                    if len(chosen) == self.k:
                        return chosen
            if limit >= 4 * self.seq:      # no z-normalised distance can be larger
                return chosen
            limit *= 2
            skip = np.array([is_blocked(i) for i in range(len(skip))])


class MatrixProfileModel(SubsequenceModel):
    def _nearest(self, model, query):
        """Distance profile (MASS formula for a z-normalised query), then pick neighbours."""
        dots = np.correlate(model.series, query, mode="valid")[:len(model.positions)]
        distances = 2.0 * self.seq - 2.0 * dots / model.std
        is_blocked, take = self._separate(model)
        chosen = []
        for i in np.argsort(distances, kind="stable"):
            if not is_blocked(i):
                chosen.append(i)
                take(i)
                if len(chosen) == self.k:
                    break
        return chosen