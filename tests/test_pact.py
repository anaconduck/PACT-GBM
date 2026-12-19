from types import SimpleNamespace

import numpy as np
import pytest

from pact_gbm.exceptions import DataError
from pact_transfer import PACTClassifier, predict_primary
from pact_transfer.experiment import get_fold, report
from pact_transfer.model import VARIANTS, fit_partition


@pytest.fixture
def sample():
    x = np.random.default_rng(31).normal(size=(48, 6))
    return x, np.tile([0, 1], 24), [f"s{i}" for i in range(48)], np.c_[x[:, :2], np.ones(48)]


def test_transfer_is_crossfitted(sample):
    x, y, ids, z = sample
    state, meta = fit_partition(x, y, ids, bank=(ids, z, y), epochs=3)
    assert meta["active"] and meta["plan"].sum() == pytest.approx(0.75)
    assert meta["weights"][-1] == 0
    for cut in meta["cuts"]:
        assert set(cut["held_out"]).isdisjoint(cut["transform_fit"] + cut["ridge_fit"])
    z[0] += 100
    _, changed = fit_partition(x, y, ids, bank=(ids, z, y), epochs=3)
    np.testing.assert_array_equal(meta["predicted"][0], changed["predicted"][0])
    assert set(state) == {"center", "scale", "basis", "gamma", "dual", "bias"}


def test_fallback(sample):
    x, y, ids, z = sample
    a, meta = fit_partition(x, y, ids, bank=(ids, z * 0, y), epochs=3)
    b, ctrl = fit_partition(x, y, ids, variant="primary_only", epochs=3)
    assert not meta["active"] and meta["history"] == ctrl["history"]
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


def test_kernel_gradient_and_predict(sample):
    from pact_transfer.kernel import design, weighted_objective
    from scipy.optimize import check_grad

    x, y, ids, z = sample
    features, _, _ = design(x)
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    edges = (pos, neg, np.eye(24) / 24)
    args = (features, y, edges, 0.25, np.linspace(0.7, 1.3, len(y)))
    error = check_grad(
        lambda v: weighted_objective(v, *args)[0],
        lambda v: weighted_objective(v, *args)[1],
        np.linspace(-0.3, 0.3, features.shape[1] + 1),
    )
    assert error < 1e-5
    z[:4] = np.nan
    clf = PACTClassifier().fit(x, y, z)
    assert clf.transfer_active_
    np.testing.assert_allclose(clf.predict_proba(x)[:, 1], predict_primary(x, clf.state_))


def test_fold_and_report(sample, tmp_path):
    x, y, ids, z = sample
    base = tmp_path / "outputs/smoke"
    fold = dict(fit=ids[:-8], test=ids[-8:], seed=17, fold=0)

    def train_indices(keys):
        assert set(keys).isdisjoint(fold["test"])
        return [ids.index(i) for i in keys]

    study = SimpleNamespace(
        plan=dict(ids=ids, genes=[], folds=[fold]),
        records={i: dict(is_external=False) for i in ids},
        rna=set(ids),
        y=lambda keys: y[train_indices(keys)],
        raw=lambda keys: (z[train_indices(keys)], np.isfinite(z[train_indices(keys)])),
        names=["a", "b", "c"],
        cfg=SimpleNamespace(
            experiments=SimpleNamespace(transport_mass=0.75, max_edges=10000, split_seeds=[17])
        ),
    )
    args = (study, dict(zip(ids, x)), fold, base, "test", VARIANTS)
    first = get_fold(*args, epochs=3)
    saved = get_fold(*args, epochs=3)
    for name in VARIANTS:
        np.testing.assert_array_equal(first["scores"][name], saved["scores"][name])
    with pytest.raises(DataError):
        get_fold(*args, epochs=4)
    original = args[1][ids[-1]]
    args[1][ids[-1]] = np.full_like(original, 100)
    with pytest.raises(DataError, match="Stored predictions"):
        get_fold(*args, epochs=3)
    args[1][ids[-1]] = original
    study.plan["ids"] = fold["test"]
    study.y = lambda keys: y[[ids.index(i) for i in keys]]
    rows = [
        dict(
            patient_id=i,
            seed=17,
            model=k,
            threshold=0.5,
            predicted_probability=p,
            predicted_label=int(p >= 0.5),
        )
        for k, probs in saved["scores"].items()
        for i, p in zip(fold["test"], probs)
    ]
    history = [
        dict(model=method, epoch=e, classification=c, ranking=r, relation=d, total=t)
        for method in VARIANTS
        for e, c, r, d, t in saved["info"][method]["history"]
    ]
    paths = [
        dict(pathway=k, seed=17, fold=0, weight=w, active=saved["info"]["pact"]["active"])
        for k, w in zip(study.names, saved["info"]["pact"]["weights"], strict=True)
    ]
    summary = report(study, base, rows, paths, history, VARIANTS)
    assert len(summary["checksums"]) == 8
    assert all(
        (base / "figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        for name in ("roc_pr", "confusion", "training_loss", "pathways")
    )
    assert summary["active_folds"] == 1 and (base / "summary.json").is_file()


def test_public_cli_no_research_outputs(tmp_path, monkeypatch):
    from pact_transfer.cli import main

    monkeypatch.chdir(tmp_path)
    main(["smoke"])
    with pytest.raises(SystemExit) as exc:
        main(["internal", "--stacked"])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_rbf_matched_control_and_transfer(sample):
    x, y, ids, z = sample
    state, info = fit_partition(x, y, ids, bank=(ids, z, y))
    control, baseline = fit_partition(x, y, ids, variant="primary_only")
    assert info["converged"] and info["active"]
    for key in ("center", "scale", "basis", "gamma"):
        np.testing.assert_array_equal(state[key], control[key])
    for key in ("pilot", "sample_weight"):
        np.testing.assert_array_equal(info[key], baseline[key])
    for c in (0, 1):
        assert np.mean(info["sample_weight"][y == c]) == pytest.approx(1)
    for cut in info["pilot_cuts"]:
        assert set(cut["fit"]).isdisjoint(cut["held"])
        assert set(cut["fit"] + cut["held"]) == set(ids)
    assert np.max(np.abs(predict_primary(x, state) - predict_primary(x, control))) > 1e-6
    assert np.all(np.diff([row[-1] for row in info["history"]]) <= 1e-10)
    _, random = fit_partition(x, y, ids, bank=(ids, z, y), variant="random_coupling")
    assert not np.array_equal(info["plan"], random["plan"])
    for axis in [0, 1]:
        np.testing.assert_allclose(np.sort(random["plan"].sum(axis)), np.sort(info["plan"].sum(axis)))
    _, ind = fit_partition(x, y, ids, bank=(ids, z, y), variant="independent")
    np.testing.assert_allclose(ind["plan"], np.outer(info["plan"].sum(1), info["plan"].sum(0)) / 0.75)


def test_paired_pooling_rejects_duplicate_and_missing():
    import pandas as pd
    from pact_transfer.journal import pooled, panel_metrics

    df = pd.DataFrame(
        dict(model=["ef"] * 4, patient_id=["a", "b", "b", "a"], seed=[1, 1, 2, 2], p=[0.2, 0.5, 0.6, 0.4])
    )
    np.testing.assert_allclose(pooled(df, "ef", ["b", "a"], [1, 2]), [0.55, 0.3])
    for invalid in (df.iloc[:-1], pd.concat([df, df.iloc[:1]])):
        with pytest.raises(DataError):
            pooled(invalid, "ef", ["b", "a"], [1, 2])
    assert panel_metrics([1, 0, 0, 0], [0.8, 0.7, 0.6, 0.1])["f1"] == 0.5


def test_reference_margin_gradient_and_mri_export(sample):
    from pact_transfer.baselines import reference_margins, fit_baseline, predict
    from pact_transfer.kernel import design, weighted_objective
    from scipy.optimize import check_grad

    x, y, ids, _ = sample
    z = np.c_[y, x[:, 0]]
    rows = np.arange(len(y))
    edges, meta = reference_margins(z, y, rows)
    pos, neg, q, rho = edges
    assert (y[pos] == 1).all() and (y[neg] == 0).all()
    assert q.sum() == pytest.approx(1) and (rho[q > 0] > 0.1).all()
    assert meta["retained_pairs"] == np.count_nonzero(q)
    phi, _, _ = design(x)
    args = (phi, y, edges, 0.25, np.linspace(0.8, 1.2, len(y)))
    error = check_grad(
        lambda v: weighted_objective(v, *args)[0],
        lambda v: weighted_objective(v, *args)[1],
        np.linspace(-0.1, 0.1, phi.shape[1] + 1),
    )
    assert error < 1e-5

    def train(donor):
        return fit_baseline(
            x,
            y,
            ids,
            bank=(ids + ["donor"], np.vstack([z, donor]), np.r_[y, 1]),
            seed=17,
            variant="rank_transfer",
            epochs=200,
        )

    state, audit = train([10.0, 5.0])
    other, _ = train([-100.0, 50.0])
    assert audit["active"] and audit["bank"] == ids
    assert set(state) == {"center", "scale", "basis", "gamma", "dual", "bias"}
    np.testing.assert_array_equal(predict("rank_transfer", x, state), predict_primary(x, other))
    same, diag = reference_margins(z * 0, y, rows)
    assert same is None and diag["retained_pairs"] == 0 and diag["fallback"]


def test_leaders_allow_control_win_and_ties():
    import pandas as pd
    from pact_transfer.journal import mark_best

    panel = mark_best(
        pd.DataFrame(
            dict(method=["MRI", "ablation", "PACT"], auroc=[0.9, 0.8, 0.7], accuracy=[0.8, 0.7, 0.8])
        )
    )
    assert panel.best_auroc.tolist() == [True, False, False]
    assert panel.best_accuracy.tolist() == [True, False, True]


def test_ablation_controls_and_diagnostics(sample, tmp_path):
    import pandas as pd
    from pact_transfer.ablation import report_ablation, LABELS
    from pact_gbm.utils.io import write_json

    x, y, ids, z = sample
    frames, info = {}, {}
    for name in LABELS:
        state, info[name] = fit_partition(x, y, ids, bank=(ids, z, y), variant=name)
        frames[name] = pd.DataFrame(dict(y=y, p=predict_primary(x, state)), index=ids)
    changed, _ = fit_partition(x, y, ids, bank=(ids, z[::-1], y), variant="prototype")
    np.testing.assert_array_equal(predict_primary(x, changed), frames["prototype"].p)
    assert info["pact"]["strength"] == info["prototype"]["strength"] == 4
    for strength in [1, 0.25]:
        for prefix, base in [("ot", "pact"), ("flat", "prototype")]:
            m = info[f"{prefix}_{strength if strength == 1 else '025'}"]
            assert m["strength"] == strength
            np.testing.assert_array_equal(m["plan"], info[base]["plan"])
    for name in ["no_pilot", "no_pilot_mri"]:
        assert not info[name]["pilot_cuts"]
        assert np.all(info[name]["sample_weight"] == 1)
    folder = tmp_path / "outputs/smoke"
    write_json(folder / "folds/17_0/complete.json", dict(body=dict(info=info, test=[])))
    result = report_ablation(folder, frames, dict(folds=[dict(seed=17, fold=0, test=[])]), folder).set_index(
        "model"
    )
    assert result.loc["pact", "mean_plan_tv"] == 0
    assert result.loc["independent", "mean_plan_tv"] > 0
    assert result.loc["pact", "changed_decisions"] == 0
    assert len(pd.read_csv(folder / "ranking_strength.csv")) == 12
