import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from pact_gbm.exceptions import DataError


class AnchorRegressor:
    def __init__(self, alpha: float = 10):
        self.alpha = alpha

    def fit(self, features: np.ndarray, targets: np.ndarray, mask: np.ndarray, ids: list[str]):
        if len(features) != len(targets) or len(features) != len(ids) or not len(features):
            raise DataError("Anchor Ridge requires matching nonempty patient rows")
        self.scaler = StandardScaler().fit(features)
        self.pca = PCA(n_components=min(24, len(features) - 1, features.shape[1]), svd_solver="full").fit(
            self.scaler.transform(features)
        )
        x = self.pca.transform(self.scaler.transform(features))
        self.models = []
        self.fit_ids_by_pathway = []
        for m in range(targets.shape[1]):
            valid = mask[:, m] & np.isfinite(targets[:, m])
            if valid.sum() >= 2 and np.var(targets[valid, m]) > 1e-12:
                self.models.append(Ridge(alpha=self.alpha, solver="lsqr").fit(x[valid], targets[valid, m]))
                self.fit_ids_by_pathway.append([pid for pid, ok in zip(ids, valid) if ok])
            else:
                self.models.append(None)
                self.fit_ids_by_pathway.append([])
        self.ids = list(ids)
        return self

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.pca.transform(self.scaler.transform(features))
        predictions = np.zeros((len(x), len(self.models)))
        mask = np.zeros_like(predictions, dtype=bool)
        for m, model in enumerate(self.models):
            if model is not None:
                predictions[:, m] = model.predict(x)
                mask[:, m] = True
        return predictions, mask
