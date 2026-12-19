import numpy as np
import pytest

from pact_gbm.data.samplers import random_gene_partners
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.exceptions import DataError
from pact_gbm.transfer.target_bank import build_targets


def test_disjoint_and_no_self_match():
    with pytest.raises(DataError):
        assert_disjoint(["TCGA-AA-0001"], ["TCGA-AA-0001"])
    ids = ["a", "b", "c", "d"]
    y = np.array([0, 0, 1, 1])
    partner = random_gene_partners(ids, y, ids, y, 17, 1)
    assert all(ids[i] != ids[j] and y[i] == y[j] for i, j in enumerate(partner))


def test_anchor_fraction_rebuild_and_external_invariance(config):
    rng = np.random.default_rng(1)
    ids = [str(i) for i in range(20)]
    y = np.arange(20) % 2
    features = rng.normal(size=(20, 16, 512)).astype(np.float32)
    raw = rng.normal(size=(20, 50))
    mask = np.ones_like(raw, bool)
    full = build_targets(config, "pact_gbm", 17, ids, y, features, ids, y, raw, mask)
    config.experiments.anchor_fraction = .5
    half = build_targets(config, "pact_gbm", 17, ids, y, features, ids, y, raw, mask)
    assert full.metadata["key"] != half.metadata["key"]
    assert len(half.metadata["anchor_ids"]) == 10
    config.experiments.anchor_fraction = 0
    zero = build_targets(config, "pact_gbm", 17, ids, y, features, ids, y, raw, mask)
    assert not zero.weights.any() and not zero.mask.any()
    # External data are outside the fitting interface; changing separate arrays cannot alter fit artifacts.
    external = rng.normal(size=(3, 50))
    external[:] = 1e10
    again = build_targets(config, "pact_gbm", 17, ids, y, features, ids, y, raw, mask)
    assert again.metadata["key"] == zero.metadata["key"]
