"""
HDBSCAN clustering of input windows using correlation as the similarity measure.

Each window (close path + features) is averaged into POINTS steps, every channel is
standardised within the window, and the window is flattened. Two windows are compared by
Pearson correlation r. HDBSCAN gets the distance sqrt(2 * (1 - r)), which is the Euclidean
distance between standardised windows and ranks pairs exactly like correlation.

Because each window is standardised, level and size are ignored: a small flat move and a
large move with the same shape count as the same pattern.

Each stored pattern is represented by its medoid and a correlation-distance radius.
Data preparation, targets, the band, direction logic, testing and limits are inherited
from ClusterModel. cluster.py is not edited.
"""
import numpy as np
from sklearn.cluster import HDBSCAN

from app import progress
from app.forecasting.cluster import MIN_CLUSTER_SIZE, ClusterModel, Patterns

POINTS = 48           # each window is averaged down to this many steps
MAX_WINDOWS = 2500    # the distance matrix is N x N


def _standardise_columns(window):
    """Each channel of one window to mean 0, standard deviation 1 (flat channels become zero)."""
    centred = window - window.mean(axis=0, keepdims=True)
    std = centred.std(axis=0, keepdims=True)
    return centred / np.where(std > 0, std, np.inf)


def _standardise_rows(matrix):
    """Each row to mean 0, standard deviation 1 (flat rows become zero)."""
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    std = centred.std(axis=1, keepdims=True)
    return centred / np.where(std > 0, std, np.inf)


def correlation_distance_matrix(flat):
    """Symmetric N x N matrix of sqrt(2 * (1 - r)) between flattened windows."""
    z = _standardise_rows(flat)
    r = (z @ z.T) / flat.shape[1]
    dist = np.sqrt(np.clip(2.0 * (1.0 - r), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    return dist


def correlation_distances(query, candidates):
    """Distance from one flattened window to many flattened windows. Returns (count,)."""
    q = _standardise_rows(query.reshape(1, -1))[0]
    c = _standardise_rows(candidates)
    r = (c @ q) / query.size
    return np.sqrt(np.clip(2.0 * (1.0 - r), 0.0, None))


class CorrPatterns(Patterns):
    """The fitted model: correlation pattern medoids, plus the general spread."""
    KEYS = ("base", "middle", "medoids", "radius", "count", "center", "p_up", "bounds")


class CorrClusterModel(ClusterModel):
    def __init__(self, df, output, cfg):
        super().__init__(df, output, cfg)
        self.points = min(POINTS, self.seq)
        self._last = None                       # cache: (model, t, result)

    def _window(self, t):
        """One window as standardised channels, shape (points, channels)."""
        start = t - self.seq + 1
        parts = [self.extra[start:t + 1]]
        if self.use_close:
            price = (self.lc[start:t + 1] - self.lc[t]) / (self.vol[t] * np.sqrt(self.seq))
            parts.insert(0, price[:, None])
        window = np.column_stack(parts)
        averaged = np.array([part.mean(axis=0) for part in np.array_split(window, self.points)])
        return _standardise_columns(averaged)

    def fit(self, end):
        """Use only cases whose full outcome was complete at `end`."""
        progress.report(f"{progress.stage}: building windows")
        last = end - self.horizon
        step = max(1, self.seq // 10, -(-(last - self.first + 1) // MAX_WINDOWS))
        rows = np.arange(last, self.first - 1, -step)[::-1]        # newest case always included
        if len(rows) < 10:
            raise ValueError("Not enough history for these lengths. Choose an earlier 'From' date.")
        windows = np.array([self._window(t) for t in rows])
        outcomes = np.array([self._target(t) for t in rows])
        dist = correlation_distance_matrix(windows.reshape(len(rows), -1))
        progress.check()

        progress.report(f"{progress.stage}: clustering {len(rows):,} windows by correlation")
        labels = HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=2,
                         metric="precomputed", cluster_selection_method="leaf").fit_predict(dist)
        progress.check()

        gap = max(self.seq, self.horizon)          # neighbouring windows are the same event
        medoids, radius, count, center, p_up, bounds = [], [], [], [], [], []
        for label in range(labels.max() + 1):
            keep = []
            for i in np.flatnonzero(labels == label):
                if not keep or rows[i] - rows[keep[-1]] >= gap:
                    keep.append(i)
            if len(keep) < self.min_occurrences:   # happened too few times: noise
                continue
            within = dist[np.ix_(keep, keep)]
            medoid = keep[int(np.argmin(within.sum(axis=1)))]
            medoids.append(windows[medoid])
            radius.append(dist[medoid, keep].max() + 1e-6)
            count.append(len(keep))
            member_outcomes = outcomes[keep]
            center.append(member_outcomes.mean(axis=0) if self.output == "gaussian"
                          else np.median(member_outcomes, axis=0))
            p_up.append((member_outcomes > 0).mean(axis=0))
            bounds.append(self._spread(member_outcomes))   # used only from OWN_BOUNDS up

        middle = outcomes.mean(axis=0) if self.output == "gaussian" else np.median(outcomes, axis=0)
        return CorrPatterns(base=self._spread(outcomes), middle=middle, medoids=medoids,
                            radius=radius, count=count, center=center, p_up=p_up, bounds=bounds)

    def restore(self, state):
        fitted = CorrPatterns(**state)
        channels = self.extra.shape[1] + int(self.use_close)
        if fitted.medoids.size and fitted.medoids.shape[1:] != (self.points, channels):
            raise ValueError("This correlation model does not match its settings. Train it again.")
        return fitted

    def _match(self, model, t):
        """(index, closeness 0.5-1) of the nearest medoid whose radius covers this window, or None."""
        if not len(model.count):
            return None
        if self._last is not None and self._last[0] is model and self._last[1] == t:
            return self._last[2]
        progress.check()
        flat_medoids = model.medoids.reshape(len(model.medoids), -1)
        distances = correlation_distances(self._window(t).reshape(-1), flat_medoids)
        ratio = distances / model.radius
        best = int(np.argmin(ratio))
        found = (best, 1 - ratio[best] / 2) if ratio[best] <= 1 else None
        self._last = (model, t, found)
        return found