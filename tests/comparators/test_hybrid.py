from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pact_gbm.evaluation import hybrid
from pact_gbm.evaluation.internal import accuracy_summary, joint_targets
from pact_gbm.exceptions import DataError
from pact_gbm.runner import parser, execute
from pact_gbm.training.design import directory
from pact_gbm.training.operating_point import CHECKPOINTS, inner_choice
from pact_gbm.utils.hashing import object_hash
from pact_gbm.utils.io import write_json


def test_no_neural_training_or_report_only():
    def dry(*args):
        return execute(parser().parse_args(["internal", "--hybrid", "--dry-run", *args]))

    core = dry("--core")
    assert core["spatial_features"] and core["epochs"] == 200
    assert core["fits"] == 0 and core["classical_fits"] == 200
    assert dry()["classical_fits"] == 200
    assert dry("--one-seed")["classical_fits"] == 40
    with pytest.raises(DataError):
        dry("--report-only")


def test_support_and_contiguous_peaks():
    x = np.zeros((16, 1025))
    x[:7, -1] = 0.2
    x[[1, 2, 3], 896] = 9
    a = hybrid.descriptor(x)
    assert a[-128] == 9
    x[7:, :-1] = 999
    x[:7, -1] = 0.8
    np.testing.assert_array_equal(a, hybrid.descriptor(x))
    x[2, -1] = 0
    # The only valid triplets start at index 3 or 4.
    assert hybrid.descriptor(x)[-128] == 3
    x[:, -1] = 0
    with pytest.raises(DataError):
        hybrid.descriptor(x)


def test_selection_guard_and_neural_fallback():
    y = np.tile([0, 1], 10)
    p = np.where(y == 1, 0.55, 0.45)
    bad = 1 - y
    w, trials = hybrid.select_weights(y, np.column_stack([p, bad, bad]))
    assert len(trials) == 15 and sum(t["selected"] for t in trials) == 1
    assert any(not t["eligible"] for t in trials)
    np.testing.assert_array_equal(w, [1, 0, 0])
    w, _ = hybrid.select_weights(y, np.column_stack([p, y, bad]))
    assert w[0] >= 0.5 and w[1] > 0 and w[2] == 0 and w.sum() == 1
    with pytest.raises(DataError):
        hybrid.select_weights(y, np.full((20, 3), np.nan))


def test_joint_thresholds_use_unrounded_values():
    df = pd.DataFrame(dict(y=np.ones(111), decision=[1] * 95 + [0] * 16))
    result = accuracy_summary(df, [95 / 111], targets=(85, 86, 87))
    joint_targets(result, 0.89999999)
    assert not result["targets"][0]["both_reached"]
    joint_targets(result, 0.9)
    assert [r["required_correct"] for r in result["targets"]] == [95, 96, 97]
    assert [r["both_reached"] for r in result["targets"]] == [True, False, False]


def test_nested_hybrid_no_test_labels_and_patient_alignment(tmp_path):
    ids = list("abcdefgh")
    outer = ["x", "z"]
    rng = np.random.default_rng(3)
    data = {i: rng.normal(size=(16, 1025)) for i in ids + outer}
    for x in data.values():
        x[:, -1] = 0.9
    f = dict(
        fit=ids,
        test=outer,
        seed=17,
        fold=0,
        inner=[dict(fit=ids[4:], test=ids[:4]), dict(fit=ids[:4], test=ids[4:])],
    )
    calls = []

    def labels(group):
        calls.append(group)
        return np.array([ids.index(i) % 2 for i in group])  # Outer labels unavailable.

    study = SimpleNamespace(
        cfg=SimpleNamespace(experiments=SimpleNamespace(bootstrap_resamples=20)),
        plan=dict(ids=ids + outer, folds=[f]),
        y=labels,
        extra_features=data,
        root=tmp_path / "outputs/smoke",
        fingerprint="fixture",
    )
    base = directory(study) / "17_0" / hybrid.REFERENCE
    jobs, runs = [], []
    for j, cut in enumerate(f["inner"]):
        trace = {str(t): [0.2, 0.8, 0.2, 0.8] for t in CHECKPOINTS}
        run = dict(
            method=hybrid.REFERENCE,
            seed=17,
            fit=cut["fit"],
            val=cut["test"],
            validation_trace=trace,
            trace_hash=object_hash(trace),
        )
        path = base / "trial" / str(j)
        write_json(path / "complete.json", run)
        jobs.append(str(path))
        runs.append(run)
    _, choice = inner_choice(runs, np.tile([0, 1], 4))
    write_json(base / "selection.json", dict(best=dict(jobs=jobs, **choice)))
    engine = hybrid.Hybrid(study, study.root / "tables")
    assert calls == [ids[4:], ids[:4], ids, ids]
    raw = pd.DataFrame(
        dict(
            patient_id=outer,
            seed=17,
            fold=0,
            threshold=0.5,
            predicted_probability=[0.4, 0.8],
            true_label=[0, 1],
        )
    )
    a = engine.combine("pact_gbm", raw).set_index("patient_id")
    b = engine.combine(hybrid.REFERENCE, raw.iloc[::-1].assign(true_label=[0, 1])).set_index("patient_id")
    np.testing.assert_array_equal(a.predicted_probability, b.loc[outer].predicted_probability)
    summary = engine.finish()
    assert summary["total_folds"] == 1
    original = summary["components"][0]
    assert original["delta_auroc_low"] == original["delta_auroc_high"] == 0
    assert original["seed_disagreements"] == 0
    with pytest.raises(DataError):
        engine.combine("pact_gbm", raw.iloc[:1])
    f["inner"][0]["fit"] = ids[4:] + outer
    with pytest.raises(DataError):
        hybrid.fit_fold(study, f, {})
