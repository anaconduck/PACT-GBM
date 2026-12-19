import numpy as np
from sklearn import metrics

from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.evaluation.statistics import holm, paired_bootstrap, paired_dz, permutation_test


def test_metrics_sklearn_and_edge_cases():
    y = np.array([0, 1, 1, 0, 0, 1, 0, 1])
    p = np.array([.1, .7, .4, .6, .2, .8, .9, .6])
    result = classification_metrics(y, p)
    assert result["auroc"] == metrics.roc_auc_score(y, p)
    assert result["mcc"] == metrics.matthews_corrcoef(y, p >= .5)
    assert result["brier"] == metrics.brier_score_loss(y, p)
    single = classification_metrics(np.zeros(4, dtype=int), np.full(4, .5))
    assert single["auroc"] is None and single["auprc"] is None
    assert single["sensitivity"] is None
    constant = classification_metrics(y, np.full(8, .5))
    assert constant["auroc"] == .5
    assert constant["calibration_slope"] is None


def test_paired_statistics():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([.2, .5, .1, .7, .9, .8])
    boot = paired_bootstrap(y, {"a": p, "b": p.copy()}, "a", 30)
    assert boot["paired_difference"]["b"] == [0., 0.]
    permutation = permutation_test(y, p, 1-p, 30, 17)
    assert permutation == permutation_test(y, p, 1-p, 30, 17)
    assert permutation_test(y, p, p, 30)["p_value"] == 1
    adjusted = holm([.01, .04, .03, None], family_size=7)
    assert adjusted[3] is None
    assert adjusted[0] <= adjusted[2] <= adjusted[1] <= 1
    assert paired_dz(np.array([1.]))["value"] is None
    assert paired_dz(np.array([1., 1.]))["value"] is None
