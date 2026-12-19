from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import read_json


def load_features(
    records: dict[str, dict],
    ids: list[str],
    expected_weights: str | None = None,
    expected_preprocessing: str | None = None,
) -> np.ndarray:
    result = []
    for pid in ids:
        value = records[pid].get("feature_path")
        if not value:
            raise DataError(f"Missing frozen features for {pid}; run extract-features")
        path = Path(value)
        meta = read_json(path.with_suffix(".json"))
        if meta["feature_hash"] != file_hash(path):
            raise DataError(f"Corrupted feature cache for {pid}")
        if meta["inputs"]["patient_id"] != pid:
            raise DataError(f"Feature identity mismatch for {pid}")
        prepared = records[pid].get("prepared_path")
        if prepared and meta["inputs"]["prepared_hash"] != file_hash(Path(prepared)):
            raise DataError(f"Stale features after preprocessing change for {pid}; run extract-features")
        if expected_weights and meta["inputs"]["weights_hash"] != expected_weights:
            raise DataError(f"Stale features from different weights for {pid}; run extract-features")
        if (
            expected_preprocessing
            and meta["inputs"].get("preprocessing", {}).get("config_hash") != expected_preprocessing
        ):
            raise DataError(
                f"Stale preprocessing configuration in features for {pid}; run prepare and extract-features"
            )
        with np.load(path) as obj:
            features = obj["features"].astype(np.float32)
        if features.shape != (16, 512) or not np.isfinite(features).all():
            raise DataError(f"Invalid feature cache for {pid}")
        result.append(features)
    return np.stack(result)


class FeatureDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.from_numpy(features.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {"features": self.features[index], "label": self.labels[index], "index": index}
