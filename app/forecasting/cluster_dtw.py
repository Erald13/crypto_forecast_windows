"""
HDBSCAN clustering of input windows using Dynamic Time Warping (DTW) distance.

Same idea as cluster.py, with two changes:
  1. Windows are grouped by a DTW distance matrix (sklearn HDBSCAN with metric="precomputed"),
     not by Euclidean distance on PCA components.
  2. Each stored pattern is represented by its medoid (the real window closest on average to
     the other members) and a DTW radius, instead of a mean point in PCA space.

Data preparation, targets, the band (quantile or gaussian), direction logic, testing and
limits are inherited unchanged from ClusterModel. cluster.py and knn_dtw.py are not edited.
"""
import numpy as np
from sklearn.cluster import HDBSCAN

from app import progress
from app.forecasting.cluster import MIN_CLUSTER_SIZE, ClusterModel, Patterns
from app.forecasting.knn_dtw import BAND_SHARE, DTW_POINTS, dtw_distances

MAX_WINDOWS = 1500      # the DTW matrix is N x N; longer histories are thinned to this many windows


class DtwPatterns(Patterns):
    """The fitted model: DTW pattern medoids, plus the general spread."""
    KEYS = ("base", "middle", "medoids", "radius", "count", "center", "p_up", "bounds")


class DtwClusterModel(ClusterModel):
    def __init__(self, df, output, cfg):
        super().__init__(df, output, cfg)
        self.points = min(DTW_POINTS, self.seq)                      # steps per window
        self.band = max(1, int(round(self.points * BAND_SHARE)))     # Sakoe-Chiba band
        self._last = None                                            # cache: (model, t, result)

    def _window(self, t):
        """One window as a short multi-channel sequence, shape (points, channels)."""
        start = t - self.seq + 1
        parts = [self.extra[start:t + 1]]
        if self.use_close:
            price = (self.lc[start:t + 1] - self.lc[t]) / (self.vol[t] * np.sqrt(self.seq))
            parts.insert(0, price[:, None])
        window = np.column_stack(parts)
        return np.array([part.mean(axis=0) for part in np.array_split(window, self.points)])

    def _distance_matrix(self, windows):
        """Symmetric matrix of DTW distances (square root of the squared DTW cost)."""
        count = len(windows)
        dist = np.zeros((count, count))
        for i in range(count - 1):                 # upper triangle only, then mirror it
            progress.check()
            dist[i, i + 1:] = np.sqrt(dtw_distances(windows[i], windows[i + 1:], self.band))
            if i % 100 == 0:
                progress.report(f"DTW distances {i + 1:,}/{count:,}")
        return dist + dist.T

    def fit(self, end):
        """Use only cases whose full outcome was complete at `end`."""
        progress.report(f"{progress.stage}: building windows")
        last = end - self.horizon
        if self.cfg.get("stride"):                 # candles between windows, set in Settings
            step = self.cfg["stride"]
        else:
            step = max(1, self.seq // 2, -(-(last - self.first + 1) // MAX_WINDOWS))
        rows = np.arange(last, self.first - 1, -step)[::-1]        # newest case always included
        if len(rows) < 10:
            raise ValueError("Not enough history for these lengths. Choose an earlier 'From' date.")
        windows = np.array([self._window(t) for t in rows])
        outcomes = np.array([self._target(t) for t in rows])
        dist = self._distance_matrix(windows)

        progress.report(f"{progress.stage}: clustering {len(rows):,} windows with DTW")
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
        return DtwPatterns(base=self._spread(outcomes), middle=middle, medoids=medoids,
                           radius=radius, count=count, center=center, p_up=p_up, bounds=bounds)

    def restore(self, state):
        fitted = DtwPatterns(**state)
        channels = self.extra.shape[1] + int(self.use_close)
        if fitted.medoids.size and fitted.medoids.shape[1:] != (self.points, channels):
            raise ValueError("This DTW model does not match its settings. Train it again.")
        return fitted

    def _match(self, model, t):
        """(index, closeness 0.5-1) of the nearest medoid whose DTW radius covers this window, or None."""
        if not len(model.count):
            return None
        if self._last is not None and self._last[0] is model and self._last[1] == t:
            return self._last[2]
        progress.check()
        distances = np.sqrt(dtw_distances(self._window(t), model.medoids, self.band))
        ratio = distances / model.radius
        best = int(np.argmin(ratio))
        found = (best, 1 - ratio[best] / 2) if ratio[best] <= 1 else None
        self._last = (model, t, found)
        return found