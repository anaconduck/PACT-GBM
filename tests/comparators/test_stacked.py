from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pact_gbm.evaluation import hybrid, stacked
from pact_gbm.exceptions import DataError
from pact_gbm.runner import execute, parser
from pact_gbm.utils.io import read_json


def test_plan_reuses_neural_jobs():
    def dry(*args):
        return execute(parser().parse_args(["internal", "--stacked", "--dry-run", *args]))

    plan = dry("--core")
    assert plan["epochs"] == 200 and plan["spatial_features"]
    assert (plan["fits"], plan["classical_fits"], plan["stack_fits"]) == (0, 200, 50)
    assert dry("--one-seed")["stack_fits"] == 10
    assert dry()["stack_fits"] == 50
    with pytest.raises(DataError):
        dry("--report-only")
    with pytest.raises(SystemExit):
        dry("--hybrid")


def test_monotone_stack_has_no_neural_floor():
    y = np.tile([0, 1], 20)
    x = np.column_stack([1 - y, y, np.full(len(y), 0.3)])
    m = stacked.fit_stack(x, y)
    assert m["coef"][0] == 0 and m["coef"][2] == 0 and m["coef"][1] > 0
    p = stacked.predict_stack(x, m)
    assert np.array_equal(p >= 0.5, y)
    x[:, 0] = 0.4
    np.testing.assert_array_equal(stacked.predict_stack(x, m), p)
    with pytest.raises(DataError):
        stacked.predict_stack(x, {**m, "scale": [1, 0, 1]})
    with pytest.raises(DataError):
        stacked.fit_stack(x, np.ones(len(x)))
    x[0, 0] = np.nan
    with pytest.raises(DataError):
        stacked.fit_stack(x, y)


def test_stack_manifest_alignment_and_no_test_labels(tmp_path, monkeypatch):
    fit = list("abcdef")
    test = list("xy")
    labels = dict(zip(fit, [0, 1] * 3))
    fold = dict(seed=17, fold=0, fit=fit, test=test)
    study = SimpleNamespace(
        fingerprint="smoke",
        plan=dict(ids=fit + test, folds=[fold]),
        cfg=SimpleNamespace(experiments=SimpleNamespace(bootstrap_resamples=20)),
        extra_features={i: np.full((16, 1025), 0.3) for i in fit + test},
        y=lambda ids: np.array([labels[i] for i in ids]),
    )
    inner = np.tile([[0.25, 0.3, 0.1], [0.75, 0.65, 0.9]], (3, 1))
    meta = dict(
        inner_predictions=inner,
        inner_ids=fit,
        components=hybrid.COMPONENTS,
        test_side_predictions=np.array([[0.2, 0.1], [0.8, 0.9]]),
        weights=np.array([0.5, 0.25, 0.25]),
    )
    monkeypatch.setattr(hybrid, "fit_fold", lambda *args: (meta.copy(), []))
    base = tmp_path / "outputs/smoke"
    engine = stacked.Stacked(study, base / "tables")
    raw = pd.DataFrame(
        dict(
            patient_id=test,
            seed=17,
            fold=0,
            true_label=[0, 1],
            predicted_probability=[0.1, 0.9],
            threshold=0.5,
        )
    )
    a = engine.combine("pact_gbm", raw).set_index("patient_id").loc[test]
    b = (
        engine.combine("adapted_mm_moe", raw.assign(true_label=[1, 0]).iloc[::-1])
        .set_index("patient_id")
        .loc[test]
    )
    np.testing.assert_array_equal(a.predicted_probability, b.predicted_probability)
    np.testing.assert_allclose(a.hybrid_v1, [0.125, 0.875])
    saved = read_json(base / "folds/17_0.json")
    np.testing.assert_allclose(
        stacked.predict_stack(a[stacked.COLUMNS], saved["stack"]), a.predicted_probability
    )
    np.testing.assert_allclose(
        stacked.predict_stack(a[["logistic", "trees"]], saved["classical_only"]), a.classical_only
    )
    summary = engine.finish()
    assert summary["neural_active_folds"] == 1
    assert len(summary["components"]) == 6
    with pytest.raises(DataError):
        engine.combine("pact_gbm", raw.iloc[:1])
    meta["inner_ids"] = fit[:-1] + test[:1]
    with pytest.raises(DataError):
        stacked.Stacked(study, base / "tables")


def test_paired_summary_counts_each_patient_once():
    d = pd.DataFrame(
        dict(patient_id=list("abab"), true_label=[0, 1] * 2, predicted_probability=[0.1, 0.7, 0.6, 0.8])
    )
    for k in [*stacked.COLUMNS, "classical_only", "hybrid_v1"]:
        d[k] = [0.9, 0.9, 0.9, 0.9]
    rows = stacked.paired_report(d, "pact_gbm", 30)
    assert rows[0]["corrected"] == 1 and rows[0]["newly_wrong"] == 0
    assert rows[-1]["patients"] == 2 and rows[-1]["correct"] == 2
    assert rows[-1]["seed_disagreements"] == 1
    assert rows[-1]["delta_auroc_low"] == rows[-1]["delta_auroc_high"] == 0


def test_replay_requires_same_patients_labels_and_probabilities(tmp_path):
    folder = tmp_path / "outputs/smoke"
    folder.mkdir(parents=True)
    path = folder / "prior.csv"
    data = pd.DataFrame(
        dict(
            patient_id=["x", "y"],
            fold=0,
            seed=17,
            split_hash="split",
            true_label=[0, 1],
            hybrid_v1=[0.3, 0.8],
        )
    )
    assert stacked.verify_replay(data, path, "v1")["status"] == "recomputed_only"
    old = data.rename(columns={"hybrid_v1": "predicted_probability"}).assign(hybrid_protocol="v1")
    old.iloc[::-1].to_csv(path, index=False)
    assert stacked.verify_replay(data, path, "v1")["predictions"] == 2
    for changed in [
        data.assign(patient_id=["x", "z"]),
        data.assign(true_label=[1, 0]),
        data.assign(hybrid_v1=[0.31, 0.8]),
    ]:
        with pytest.raises(DataError):
            stacked.verify_replay(changed, path, "v1")
