import numpy as np
import pytest

from pact_gbm.data.datasets import load_features
from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import save_npz, write_json


def test_cache_invalidates_source_weights_ids(tmp_path):
    prepared, feature = tmp_path / "prepared.npz", tmp_path / "features.npz"
    save_npz(prepared, images=np.zeros((1,)))
    save_npz(feature, features=np.ones((16, 512), np.float32))
    meta = {"feature_hash": file_hash(feature), "inputs": {"patient_id": "p", "prepared_hash": file_hash(prepared), "weights_hash": "weights-a"}}
    write_json(feature.with_suffix(".json"), meta)
    records = {"p": {"feature_path": str(feature), "prepared_path": str(prepared)}}
    assert load_features(records, ["p"], "weights-a").shape == (1, 16, 512)
    with pytest.raises(DataError, match="preprocessing configuration"):
        load_features(records, ["p"], "weights-a", "different-preprocessing")
    with pytest.raises(DataError, match="different weights"):
        load_features(records, ["p"], "weights-b")
    save_npz(prepared, images=np.ones((1,)))
    with pytest.raises(DataError, match="Stale"):
        load_features(records, ["p"])
    meta["inputs"]["patient_id"] = "other"
    write_json(feature.with_suffix(".json"), meta)
    with pytest.raises(DataError, match="identity"):
        load_features(records, ["p"])
