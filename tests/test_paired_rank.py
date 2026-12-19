"""Synthetic-only tests for the paired-ranking protocol."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from pact_gbm.exceptions import DataError, ResourceError
from pact_gbm.paired_rank.experiment import fold_fit, select
from pact_gbm.paired_rank.features import design, focal, patient
from pact_gbm.paired_rank.model import MAIN, VARIANTS, objective, independent, predict_mri, train_cut
from pact_gbm.paired_rank.report import comparison, standing
from pact_gbm.paired_rank.transport import agreement, match
from pact_gbm.runner import parser, execute
from pact_gbm.utils.io import read_json


def test_cli():
    def plan(*args):
        return execute(parser().parse_args(["internal", "--paired-rank", "--dry-run", *args]))

    result = plan()
    assert result["neural_fits"] == 0 and result["classifier_fits"] == 1600
    assert result["methods"] == list(VARIANTS) and not result["writes"]
    assert plan("--one-seed")["classifier_fits"] == 320
    with pytest.raises(DataError):
        plan("--report-only")


def test_covariance_agreement_rejects_reversal_and_missing():
    y = np.repeat([0, 1], 12)
    x = np.tile(np.arange(12, dtype=float), 2)[:, None]
    r = np.c_[x, x * (2 * y[:, None] - 1), x]
    mask = np.ones_like(r, dtype=bool)
    mask[:, 2] = False
    w, score, partitions = agreement(x, r, mask, y, 17)
    np.testing.assert_allclose(w, [1, 0, 0])
    assert (score[:, 1] < 0).all()
    for a, b in partitions:
        assert set(a).isdisjoint(b) and sorted(np.r_[a, b]) == list(range(24))
    assert not agreement(x, np.zeros_like(r), mask, y, 17)[0].any()


def test_matching_capacities_and_inactive_behavior():
    r = np.tile(np.arange(4.0), 2)[:, None]
    y = np.repeat([0, 1], 4)
    mask = np.ones_like(r, dtype=bool)
    p, diagnostics, gain = match(r, mask, y, np.ones(1), 0.75, 16)
    assert diagnostics["status"] == "optimal" and np.isclose(p.sum(), 0.75)
    assert (p.sum(0) <= 0.25 + 1e-9).all() and (p.sum(1) <= 0.25 + 1e-9).all()
    assert np.isclose(np.trace(p), 0.75) and gain[0] > 0
    for axis in [0, 1]:
        np.testing.assert_allclose(independent(p).sum(axis), p.sum(axis))
    q, diagnostics, _ = match(r, mask, y, np.zeros(1), 0.75, 16)
    assert not q.any() and diagnostics["status"] == "no_admissible_edges"
    with pytest.raises(ResourceError):
        match(r, mask, y, np.ones(1), 0.75, 15)


def test_pair_loss_gradient_and_zero_strength():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(8, 6))
    theta = rng.normal(size=7)
    y = np.tile([0, 1], 4)
    edges = (np.arange(1, 8, 2), np.arange(0, 8, 2), np.eye(4) / 4)

    def loss(t):
        return objective(t, x, y, edges, 0.75)

    assert check_grad(lambda t: loss(t)[0], lambda t: loss(t)[1], theta) < 1e-4
    base = objective(theta, x, y, None, 0)
    zero = objective(theta, x, y, edges, 0)
    assert base[0] == zero[0] and np.array_equal(base[1], zero[1])
    assert loss(theta)[0] > base[0] and not np.allclose(loss(theta)[1], base[1])


def test_inference_is_patient_local():
    images = np.zeros((16, 4, 224, 224), dtype=np.float32)
    images[2, :, 30:194, 30:194] = 0.2
    images[2, 1:, 50:85, 60:90] = 2
    a = focal(images)
    assert len(a) == 420 and np.isfinite(a).all()
    images[2, 3, 50:85, 60:90] = 0.2
    assert not np.allclose(focal(images), a)
    spatial = np.zeros((16, 1025))
    spatial[2, -1] = 0.45
    v = patient(images, spatial)
    z, params = design(np.stack([v, v * 0.8]))
    model = dict(theta=np.zeros(1 + z.shape[1]), **params)
    assert predict_mri(images, spatial, model) == 0.5
    with pytest.raises(DataError):
        focal(np.zeros_like(images))


def fixture():
    rng = np.random.default_rng(19)
    ids = [f"m{i:02}" for i in range(24)]
    fit, test = ids[:22], ids[22:]
    genes = ["r0", "r1"]
    y = {p: i % 2 for i, p in enumerate(ids + genes)}
    rna = {p: rng.normal(size=50) for p in ids[:20] + genes + test}
    x = {p: rng.normal(size=1284) for p in ids}
    for i in ids[:20]:
        x[i][:200] = rna[i][0]

    def labels(group):
        assert not set(group) & set(test)
        return np.array([y[i] for i in group])

    def raw(group):
        assert not set(group) & set(test)
        data = np.stack([rna[i] for i in group])
        return data, np.ones_like(data, dtype=bool)

    study = SimpleNamespace(
        plan=dict(ids=ids, genes=genes),
        rna=rna,
        y=labels,
        raw=raw,
        records={i: dict(is_external=False) for i in ids + genes},
        cfg=SimpleNamespace(experiments=SimpleNamespace(inner_folds=3, transport_mass=0.75, max_edges=1000)),
    )
    parts = [fit[j::3] for j in range(3)]
    f = dict(
        fit=fit,
        test=test,
        seed=17,
        fold=0,
        inner=[dict(fit=sorted(set(fit) - set(g)), test=g) for g in parts],
    )
    return study, f, x


def test_fold_fit_and_export(tmp_path):
    study, f, features = fixture()
    base = tmp_path / "outputs/smoke"
    with threadpool_limits(limits=1):
        result = fold_fit(study, f, features, base)
    assert set(result["predictions"]) == set(VARIANTS)
    assert result["history"] and sum(r["selected"] for r in result["selection"]) == len(VARIANTS) - 1
    for j, cut in enumerate(f["inner"]):
        audits = read_json(base / f"inner_{j}.json")["models"]
        bank = audits[MAIN]
        assert set(bank["rna_fit_ids"]).isdisjoint(cut["test"] + f["test"])
        assert bank["mri_fit_ids"] == cut["fit"]
        assert audits["mri_only"]["rna_fit_ids"] == []
        perm = audits["shuffle"]["permutation"]
        assert all(i != v for i, v in enumerate(perm[:-2]))
    with np.load(base / "mri_only_inference.npz", allow_pickle=False) as z:
        assert set(z.files) == {"center", "scale", "theta"}
        np.testing.assert_allclose(z["center"], np.mean([features[i] for i in f["fit"]], axis=0))
    f["inner"][0]["fit"].append(f["test"][0])
    with pytest.raises(DataError):
        fold_fit(study, f, features, base)


def test_no_anchor_signal_is_exact_mri_fallback():
    study, f, features = fixture()
    for i in study.rna:
        study.rna[i][:] = 1.0
    with threadpool_limits(limits=1):
        p, meta, _, _ = train_cut(study, f["fit"], f["test"], features, 17, {MAIN: [0.75], "mri_only": [0.0]})
    assert not np.any(meta[MAIN]["weights"])
    np.testing.assert_array_equal(p[MAIN], p["mri_only"])


def test_inner_choice_and_paired_deltas():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.15, 0.7, 0.9, 0.3])
    assert select(y, [p, p, p])[0] == 0.25
    a = pd.DataFrame(dict(y=y, p=p, decision=(p >= 0.5).astype(int)))
    b = a.assign(p=[0.65, 0.7, 0.9, 0.3], decision=[1, 1, 1, 0])
    result = comparison({MAIN: a, "other": b.iloc[::-1]}, 50).set_index("model")
    assert result.loc["other", "corrected"] == 1
    assert result.loc["other", "newly_wrong"] == 0
    assert result.loc["other", "delta_accuracy_pp"] == 25


def test_ranking_distinguishes_ties_and_missing_results():
    df = pd.DataFrame(
        dict(correct=[95, 95, 94], auroc=[0.94, 0.91, 0.943]), index=[MAIN, "logistic", "trees"]
    )
    assert standing(df, False)["accuracy"] == "arsip tidak lengkap"
    assert standing(df, True) == dict(accuracy="seri di posisi teratas", auroc="di bawah pembanding terbaik")
    df.loc[MAIN] = [96, 0.945]
    assert standing(df, True) == dict(accuracy="tertinggi", auroc="tertinggi")


def test_context_center_surround_and_asymmetry():
    from pact_transfer.context import neighborhood

    image = np.ones((4, 224, 224), dtype=np.float32)
    image[1, 56:65, 96:105] = 3
    valid, scores, fields = neighborhood(image)
    assert valid[60, 100]
    # Center mean, surrounding mean, center minus surround and mirror difference in T1ce.
    np.testing.assert_allclose(fields[[1, 6, 11, 16], 60, 100], [3, 1, 2, 2], atol=1e-10)
    assert scores[0, 60, 100] == pytest.approx(6)
    assert scores[0, 163, 100] == 0
    image[:, 150:177, 87:114] = 0
    assert not neighborhood(image)[0][60, 100]


def test_context_adjacent_support_and_export():
    from pact_transfer.context import context, predict_mri as predict_context

    images = np.zeros((16, 4, 224, 224), dtype=np.float32)
    with pytest.raises(DataError):
        context(images)
    images[3, :, 24:200, 24:200] = 1
    images[3, 1, 60:80, 96:116] = 3
    images[4] = images[3]
    original = context(images)
    assert original.shape == (297,) and np.isfinite(original).all()
    assert original.reshape(3, 3, 33)[0, 0, -2] > 0
    spatial = np.zeros((16, 1025))
    spatial[3:5, -1] = 0.5
    vector = np.r_[patient(images, spatial), original]
    assert vector.shape == (1997,)
    from pact_transfer.model import fit_partition, predict_primary

    state, _ = fit_partition(
        np.stack([vector, vector * 0.75]), [1, 0], ["a", "b"], variant="primary_only", epochs=2
    )
    assert predict_context(images, spatial, state) == pytest.approx(predict_primary(vector[None], state)[0])
    images[5] = images[4]
    images[4] = 0
    separated = context(images).reshape(3, 3, 33)
    assert np.all(separated[:, :, -2] == 0)
    images[1, 1, 1, 1] = np.nan
    with pytest.raises(DataError):
        context(images)
