"""
Neighbour models using Pearson correlation instead of DTW.

  kNN-Corr   compares the current window with every stored window by correlation.
  FAISS+Corr FAISS retrieves the candidates with the highest correlation directly
             (exact inner-product search over standardised windows), then the
             shortlist is filtered by min_corr and spaced out as in the DTW versions.

Each window is standardised per channel and then flattened, so level and size are ignored.
Correlation r gives the distance sqrt(2 * (1 - r)), which ranks neighbours the same way
as the correlation itself. The number of neighbours is not fixed: every separate window with
correlation of at least min_corr (set in Settings) is used, as long as there are at least
min_occ of them. Saved models, the gap between neighbours, limits and testing are the same
as the DTW versions.
"""
import math

import numpy as np

from app import progress
from app.forecasting.faiss_dtw import SHORTLIST, FaissDtwModel
from app.forecasting.knn_dtw import KnnDtwModel


MIN_CORR = 0.8          # neighbours below this correlation are ignored (Settings key: min_corr)


def profile(windows):
    """
    Standardised, flattened form of windows, shape (count, points * channels).
    Each channel is standardised within its window, then each window is standardised as a
    whole, so that the dot product of two profiles divided by their length is the correlation.
    Flat windows become all zeros.
    """
    w = np.asarray(windows, dtype=float)
    centred = w - w.mean(axis=1, keepdims=True)
    std = centred.std(axis=1, keepdims=True)
    per_channel = centred / np.where(std > 0, std, np.inf)
    flat = per_channel.reshape(len(w), -1)
    centred = flat - flat.mean(axis=1, keepdims=True)
    std = centred.std(axis=1, keepdims=True)
    return centred / np.where(std > 0, std, np.inf)


def correlation_distances(query, profiles):
    """sqrt(2 * (1 - r)) between one profile and many profiles. Returns (count,)."""
    r = (profiles @ query) / query.size
    return np.sqrt(np.clip(2.0 * (1.0 - r), 0.0, None))


class CorrMixin:
    """
    Replaces the DTW distance with correlation. Placed first in the class list, so its
    _match and describe take precedence over the DTW versions.
    """

    def _profiles(self, model):
        """Profiles of all stored windows, computed once per fitted model."""
        if getattr(model, "profiles", None) is None:
            model.profiles = profile(model.windows)
        return model.profiles

    def _candidates(self, model, window):
        """Indices of the windows to compare with. Overridden by FAISS+Corr."""
        return np.arange(len(model.windows))

    def _pick(self, model, order, distances):
        """
        Nearest separate windows, as in kNN-DTW: at least `gap` candles apart.
        Only windows with correlation >= min_corr are kept. r = 1 - d^2 / 2, so the
        distance limit is sqrt(2 * (1 - min_corr)).
        """
        limit = math.sqrt(2.0 * (1.0 - self.cfg.get("min_corr", MIN_CORR)))
        usable = distances <= limit
        self.last_counts = {"searched": len(order), "above": int(usable.sum()), "kept": 0}
        order, distances = order[usable], distances[usable]
        if len(order) < self.minimum:
            return None
        gap = max(self.seq, self.horizon)
        chosen = []
        taken = np.empty(0, dtype=int)
        for i in order[np.argsort(distances, kind="stable")]:
            if np.all(np.abs(taken - model.positions[i]) >= gap):
                chosen.append(i)
                taken = np.append(taken, model.positions[i])
        self.last_counts["kept"] = len(chosen)
        return np.array(chosen) if len(chosen) >= self.minimum else None

    def _match(self, model, t):
        """Indices of the nearest separate windows by correlation, or None when there are too few."""
        if self._last is not None and self._last[0] is model and self._last[1] == t:
            return self._last[2]
        progress.check()
        window = self._window(t)
        candidates = self._candidates(model, window)
        query = profile(window[None])[0]
        distances = correlation_distances(query, self._profiles(model)[candidates])
        result = self._pick(model, candidates, distances)
        self._last = (model, t, result)
        return result

    def describe(self, model, t):
        # super().describe runs _match first, so last_counts belongs to this window.
        text = super().describe(model, t).replace("(DTW)", "(correlation)")
        counts = getattr(self, "last_counts", None)
        if not counts:
            return text
        min_corr = self.cfg.get("min_corr", MIN_CORR)
        return (f"{text} Windows with correlation of at least {min_corr:.2f}: "
                f"{counts['above']} of {counts['searched']} searched; "
                f"{counts['kept']} kept after spacing.")


class KnnCorrModel(CorrMixin, KnnDtwModel):
    """kNN with correlation: every stored window is compared with the current one."""


class FaissCorrModel(CorrMixin, FaissDtwModel):
    """
    FAISS retrieves by correlation: the stored windows are standardised into profiles and
    indexed with an exact inner-product index. For unit-length profiles the inner product
    divided by the length is the correlation, so the top matches are the most correlated
    windows. The shortlist is then filtered by min_corr and spaced out as in the other models.
    """

    def _corr_index(self, model):
        """Exact inner-product index over the profiles; built once per fitted model."""
        index = getattr(model, "corr_index", None)
        if index is None:
            import faiss          # imported here, so the window can open first
            vectors = np.ascontiguousarray(self._profiles(model), dtype=np.float32)
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            model.corr_index = index
        return index

    def _match(self, model, t):
        """Indices of the nearest separate windows by correlation, or None when there are too few."""
        if self._last is not None and self._last[0] is model and self._last[1] == t:
            return self._last[2]
        progress.check()
        window = self._window(t)
        query = profile(window[None])[0]
        index = self._corr_index(model)
        vector = np.ascontiguousarray(query[None], dtype=np.float32)
        scores, shortlist = index.search(vector, min(SHORTLIST, index.ntotal))
        correlations = scores[0] / query.size
        distances = np.sqrt(np.clip(2.0 * (1.0 - correlations), 0.0, None))
        result = self._pick(model, shortlist[0], distances)
        self._last = (model, t, result)
        return result