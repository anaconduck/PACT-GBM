import numpy as np

from pact_gbm.exceptions import DataError


class ResidualTargetBuilder:
    def fit(self, scores: np.ndarray, labels: np.ndarray, ids: list[str], mask: np.ndarray | None = None):
        if len(scores) != len(labels) or len(ids) != len(scores) or not set(labels) <= {0, 1}:
            raise DataError("Residual fit requires matching scores, binary labels, and IDs")
        mask = np.isfinite(scores) if mask is None else mask & np.isfinite(scores)
        self.means = np.zeros((2, scores.shape[1]))
        self.valid = np.zeros_like(self.means, dtype=bool)
        self.counts = np.zeros_like(self.means, dtype=int)
        for y in [0, 1]:
            valid = mask[labels == y]
            values = np.where(valid, scores[labels == y], 0)
            counts = valid.sum(0)
            mean = values.sum(0) / np.maximum(counts, 1)
            var = np.where(valid, (values-mean)**2, 0).sum(0) / np.maximum(counts, 1)
            self.means[y] = mean
            self.counts[y] = counts
            self.valid[y] = (counts >= 2) & (var > 1e-12)
        self.ids = list(ids)
        return self

    def transform(self, scores: np.ndarray, labels: np.ndarray, mask: np.ndarray | None = None):
        mask = np.isfinite(scores) if mask is None else mask & np.isfinite(scores)
        valid = mask & self.valid[labels]
        return np.where(valid, np.where(valid, scores, 0)-self.means[labels], 0), valid

    def metadata(self) -> dict:
        return {"fit_ids": self.ids, "class_means": self.means, "valid": self.valid, "counts": self.counts}
