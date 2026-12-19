import numpy as np

from pact_gbm.evaluation.genomic_fidelity import evaluation_residual_predictions, genomic_fidelity


def test_absolute_head_converted_offline_and_fifty_rows():
    means = np.stack([np.ones(50), np.full(50, 3.)])
    labels = np.array([0, 1, 0, 1])
    residual = np.arange(4)[:, None]*np.ones((4, 50))
    absolute = residual+means[labels]
    converted = evaluation_residual_predictions(absolute, labels, means, "paired_absolute_pathway")
    np.testing.assert_array_equal(converted, residual)
    rows = genomic_fidelity(converted, residual, np.ones((4, 50), bool), np.ones(50), [str(i) for i in range(50)])
    assert len(rows) == 50 and all(row["mse_ratio"] == 0 for row in rows)


def test_degenerate_fidelity_has_explicit_undefined_reason():
    rows = genomic_fidelity(np.zeros((2, 50)), np.zeros((2, 50)), np.ones((2, 50), bool), np.zeros(50), [str(i) for i in range(50)])
    assert all(row["mse_ratio"] is None and row["spearman_rho"] is None and row["undefined_reason"] for row in rows)
