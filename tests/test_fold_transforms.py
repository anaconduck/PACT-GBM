from copy import deepcopy

import numpy as np

from pact_gbm.transfer.target_bank import build_targets


def fixture():
    rng = np.random.default_rng(321)
    ids = [f"p{i}" for i in range(20)]
    y = np.repeat([0, 1], 10)
    x = rng.normal(size=(20, 16, 512)).astype(np.float32)
    raw = rng.normal(size=(20, 50))
    return ids, y, x, raw


def test_controls_not_utility_gated_and_shuffled_before_oof(config):
    ids, y, x, raw = fixture()
    mask = np.ones_like(raw, bool)
    prototype = build_targets(config, "class_prototype", 17, ids, y, x, ids, y, raw, mask)
    random = build_targets(config, "random_targets", 17, ids, y, x, ids, y, raw, mask)
    assert np.isclose(random.weights.sum(), 1)
    np.testing.assert_array_equal(prototype.mask, random.mask)
    np.testing.assert_array_equal(prototype.paired, random.paired)
    assert not np.allclose(prototype.targets, random.targets)
    correct = build_targets(config, "pact_gbm", 17, ids, y, x, ids, y, raw, mask)
    shuffled = build_targets(config, "within_class_gene_shuffle", 17, ids, y, x, ids, y, raw, mask)
    assert correct.metadata["key"] != shuffled.metadata["key"]
    assert not np.allclose(
        correct.metadata["reliability"]["targets"], shuffled.metadata["reliability"]["targets"]
    )


def test_fit_artifacts_depend_only_on_permitted_rows(config):
    ids, y, x, raw = fixture()
    external_raw = np.full((3, 50), 100.0)
    external_labels = np.array([0, 0, 1])
    all_raw = np.concatenate([raw, external_raw])
    allowed = np.arange(len(ids))
    first = build_targets(
        config, "pact_gbm", 17, ids, y, x, ids, y, all_raw[allowed], np.ones_like(raw, bool)
    )
    all_raw[-3:] = -9999
    external_labels[:] = 1 - external_labels
    second = build_targets(
        deepcopy(config), "pact_gbm", 17, ids, y, x, ids, y, all_raw[allowed], np.ones_like(raw, bool)
    )
    assert first.metadata["key"] == second.metadata["key"]
    np.testing.assert_array_equal(first.targets, second.targets)
