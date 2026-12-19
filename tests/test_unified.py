from types import SimpleNamespace
import numpy as np
import pytest
import pandas as pd
from external_data import unified as u
from pact_gbm.exceptions import DataError
from pact_gbm.utils.io import read_json


def test_pact3d_consistent_protocol(tmp_path):
    out = tmp_path / "outputs/smoke"
    ids = [f"TCGA-{i // 12:02d}-{i:04d}" for i in range(36)]
    donors = ["TCGA-00-0100", "TCGA-05-0101"]
    keys = ids + donors
    x = np.random.default_rng(9).normal(size=(len(keys), 2093))
    features = dict(zip(ids, x[:36], strict=True))
    folds = [
        dict(seed=17, fold=j, fit=[k for k in ids if k not in ids[j::3]], test=ids[j::3]) for j in range(3)
    ]
    study = SimpleNamespace(
        plan=dict(ids=ids, genes=donors, folds=folds),
        rna=set(keys),
        records={i: dict(is_external=False) for i in keys},
        cfg=SimpleNamespace(experiments=SimpleNamespace(folds=3, transport_mass=0.75, max_edges=10000)),
        raw=lambda rows: (x[[keys.index(k) for k in rows], :3], np.ones((len(rows), 3), bool)),
        y=lambda rows: np.array([keys.index(k) % 2 for k in rows]),
    )
    oof = u.cross_validate(study, features, [17], out, epochs=2)
    assert oof.shape == (36, len(u.METHODS))
    assert len(pd.read_csv(out / "oof.csv")) == 36
    for cut in read_json(out / "partitions.json"):
        assert cut["methods"]["mri_only"]["bank"] == []
        for audit in cut["methods"].values():
            assert set(audit["held"]).isdisjoint(audit["bank"] + audit["fit"])
        info = cut["methods"][u.PRIMARY]
        for inner in info["teacher_cuts"]:
            assert set(inner["held"]).isdisjoint(inner["fit"])
            assert set(inner["held"] + inner["fit"]) == set(info["fit"])
    models = u.freeze(study, features, [17], out, epochs=2)
    scores = u.replay(out, models, x)
    np.testing.assert_allclose(scores[:, u.METHODS.index(u.PRIMARY)], scores[:, -2:].mean(1))
    legacy, _ = u.p.fit(study, features, ids, [], 17)
    np.testing.assert_allclose(scores[:, :4], u.p.predict(x, legacy), atol=1e-12)
    np.testing.assert_allclose(scores[:1], u.replay(out, models, x[:1]), atol=1e-12)
    folds[1]["test"] = folds[0]["test"]
    with pytest.raises(DataError, match="Duplicate"):
        u.cross_validate(study, features, [17], out, epochs=2)


def test_workbook(tmp_path):
    out = tmp_path / "outputs/smoke"
    scores = np.random.default_rng(4).uniform(size=(32, len(u.METHODS)))
    results, stats = u.report(out, list(range(32)), np.arange(32) % 2, scores, "synthetic")
    u.workbook(out, dict(internal=results, internal_stats=stats))
    assert set(pd.read_excel(out / "unified.xlsx", sheet_name="internal").model) == set(u.METHODS)
    assert set(stats.reference) == {u.PRIMARY} and len(stats) == len(u.METHODS) - 1


def test_target_reporting_does_not_select_the_winner(tmp_path):
    out = tmp_path / "outputs/smoke"

    def frame(n, k, r):
        return pd.DataFrame(
            dict(
                model=[u.PRIMARY, "mri_only"],
                n=n,
                correct=[k, r],
                rank_accuracy=[1 if k >= r else 2, 1],
                rank_auroc=[1, 2],
            )
        )

    u.save_results(
        out,
        dict(internal=frame(111, 99, 99), external=frame(494, 419, 420)),
        dict(internal=0.89, external=0.85),
    )
    a, b = read_json(out / "targets.json")
    assert a["required"] == 99 and a["achieved"] and not a["unique_best"]
    assert b["required"] == 420 and not b["achieved"] and b["leaders"] == "mri_only"
    assert (out / "unified.xlsx").is_file()
