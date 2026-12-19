import numpy as np
import pytest

from pact_gbm.exceptions import UnavailableError
from pact_gbm.transfer.crossfit_reliability import CrossfitReliability
from pact_gbm.transfer.residual_targets import ResidualTargetBuilder


def test_residual_means_and_invalid():
    a = np.array([[1., 0.], [3., 0.], [7., 0.], [9., 0.]])
    y = np.array([0, 0, 1, 1])
    builder = ResidualTargetBuilder().fit(a, y, list("abcd"))
    r, valid = builder.transform(a, y)
    assert np.allclose(r[y == 0].mean(0), 0)
    assert np.allclose(r[y == 1].mean(0), 0)
    assert not valid[:, 1].any()


def test_oof_exclusion_and_random_utility():
    rng = np.random.default_rng(22)
    n = 90
    x = rng.normal(size=(n, 12))
    a = rng.normal(size=(n, 50))
    a[:, 0] = 1
    y = np.arange(n) % 2
    ids = [str(i) for i in range(n)]
    out = CrossfitReliability().fit(x, ids, y, a, np.ones_like(a, bool), ids, y)
    assert out.weights[0] == 0
    assert np.mean(out.metadata["raw_utility"]) < .15
    for fold in out.metadata["inner_folds"]:
        assert not set(fold["heldout_ids"]) & set(fold["train_anchor_ids"])
        assert not set(fold["heldout_ids"]) & set(fold["transform_fit_ids"])


def test_insufficient_anchors():
    with pytest.raises(UnavailableError):
        CrossfitReliability().fit(np.ones((4, 2)), list("abcd"), np.array([0, 0, 1, 1]),
                                 np.ones((4, 50)), np.ones((4, 50), bool), list("abcd"), np.array([0, 0, 1, 1]))
