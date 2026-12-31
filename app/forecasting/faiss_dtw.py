"""
FAISS retrieval with DTW reranking.

  1. FAISS finds the past windows closest to the current one by Euclidean distance (fast).
  2. Those candidates are ranked again by DTW, which allows small shifts in time.

The limits are percentiles of what followed the best separate windows. Windows, features,
minimum and saved format are the same as in kNN-DTW. The neighbour count has its own
setting (faiss_k), and past windows are sampled more densely, because only a shortlist reaches DTW.
"""
import numpy as np

from app import progress
from app.forecasting.knn_dtw import KnnDtwModel, dtw_distances

SHORTLIST = 1000         # candidates FAISS passes to DTW


class FaissDtwModel(KnnDtwModel):
    stride_divisor = 50
    max_candidates = 8000
    k_setting = "faiss_k"

    def _index(self, model):
        """Exact L2 index over the flattened windows; built once per fitted model."""
        index = getattr(model, "index", None)
        if index is None:
            import faiss          # imported here, so the window can open first
            vectors = np.ascontiguousarray(model.windows.reshape(len(model.windows), -1),
                                           dtype=np.float32)
            index = faiss.IndexFlatL2(vectors.shape[1])
            index.add(vectors)
            model.index = index
        return index

    def _match(self, model, t):
        """Indices of the nearest separate windows, or None when there are too few."""
        if self._last is not None and self._last[0] is model and self._last[1] == t:
            return self._last[2]
        progress.check()
        query = self._window(t)
        index = self._index(model)
        vector = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        shortlist = index.search(vector, min(SHORTLIST, index.ntotal))[1][0]

        distances = dtw_distances(query, model.windows[shortlist], self.band)
        gap = max(self.seq, self.horizon)
        chosen = []
        taken = np.empty(0, dtype=int)
        for i in shortlist[np.argsort(distances, kind="stable")]:
            if np.all(np.abs(taken - model.positions[i]) >= gap):
                chosen.append(i)
                taken = np.append(taken, model.positions[i])
                if len(chosen) == self.k:
                    break
        result = np.array(chosen) if len(chosen) >= self.minimum else None
        self._last = (model, t, result)
        return result