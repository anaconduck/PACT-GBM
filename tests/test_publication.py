import numpy as np
import pandas as pd
import pytest
from pact_gbm.exceptions import DataError
from pact_transfer import external
from types import SimpleNamespace
from pact_transfer import experiment as run
from pact_transfer.publication import permutation
from pact_gbm.evaluation.statistics import permutation_test
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import read_json


@pytest.mark.parametrize("width", [8, 1997])
def test_publication(tmp_path, monkeypatch, width):
    root = tmp_path / "outputs/smoke"
    root.mkdir(parents=True)
    marker = root / "synthetic"
    marker.write_text("fixture")
    rng = np.random.default_rng(21)
    ids = [f"s{i}" for i in range(96)]
    x = rng.normal(size=(96, width))
    n = 3 if width == 8 else 50
    z = x[:, :n].copy()
    donors = [] if width == 8 else ["g0", "g1"]
    paired = set(ids) if width == 8 else set(ids) - set(ids[::8])
    all_ids = ids + donors
    z = np.vstack([z, rng.normal(size=(len(donors), n))])
    if donors:
        z[:, -1] = np.nan
    folds = []
    for k in range(2):
        train = ids[48 * k : 48 * k + 48]
        test = [i for i in ids if i not in train]
        folds.append(
            dict(seed=17, fold=k, fit=train, test=test, inner=[dict(fit=train[:32], test=train[32:])])
        )
    cfg = SimpleNamespace(
        path=lambda p: root / p,
        model=SimpleNamespace(weights="synthetic", weights_sha256=file_hash(marker)),
        experiments=SimpleNamespace(
            spatial_features=True, split_seeds=[17], transport_mass=0.75, max_edges=10000
        ),
        data=SimpleNamespace(external_manifest=None),
        synthetic=False,
        as_dict=lambda: dict(preprocessing={}),
    )
    plan = dict(ids=ids, genes=donors, folds=folds)
    plan["hash"] = object_hash(plan)
    study = SimpleNamespace(
        plan=plan,
        cfg=cfg,
        fingerprint="fixture",
        names=[f"g{i}" for i in range(n)],
        rna=paired | set(donors),
        records={
            k: dict(is_external=False, subtype="gbm" if t else "astro", age=40)
            for k, t in zip(all_ids, np.arange(len(all_ids)) % 2)
        },
        y=lambda keys: np.array([all_ids.index(i) % 2 for i in keys]),
        raw=lambda keys: (
            z[[all_ids.index(i) for i in keys]],
            np.isfinite(z[[all_ids.index(i) for i in keys]]),
        ),
    )
    monkeypatch.setattr(run, "Study", lambda *a, **kw: study)
    monkeypatch.setattr(run, "descriptors", lambda _: dict(zip(ids, x)))
    original = run.get_fold
    monkeypatch.setattr(run, "EPOCHS", 2)
    monkeypatch.setattr(run, "get_fold", lambda *a: original(*a, epochs=2))
    monkeypatch.setattr(run, "permutation_test", lambda *a: permutation_test(*a, permutations=19))
    result = run.run(cfg, run.FULL)
    if width == 8:
        prior = read_json(root / "results/pact/completed.json")
        routing = run.run(cfg, run.ROUTING_RUN)
        assert routing["routing"]["control"] == "pact"
        assert read_json(root / "results/pact/completed.json") == prior
        book = read_json(root / "results/pact/latest_routing.json")["workbook"]
        assert set(pd.read_excel(book, sheet_name="performance").model) == set(run.ROUTING_RUN)
        assert len(pd.read_excel(book, sheet_name="blend")) == 4
        assert len(pd.read_excel(book, sheet_name="pathways")) == 2 * n
    expected = set(run.FULL) - ({"paired_25"} if donors else set(run.FEATURE_STAGES))
    assert set(result["metrics"]) == expected
    folder = root / "results/pact" / read_json(root / "results/pact/completed.json")["run"]
    pub = folder / "publication"
    steps = pd.read_excel(folder / "ablation.xlsx", sheet_name="RNA_steps")
    assert list(steps.model) == [
        "primary_only",
        "prototype",
        "raw_full_uniform",
        "residual_full_uniform",
        "full_ot",
        "pact",
    ]
    assert steps.iloc[-1].accuracy == pytest.approx(result["metrics"]["pact"]["accuracy"])
    if width == 1997:
        table = pd.read_excel(folder / "ablation.xlsx", sheet_name="T05_progressive")
        assert table.width.tolist() == [896, 1280, 1700, 1997, 1997, 1997, 1997]
        assert table.model.iloc[-1] == "pact"
        np.testing.assert_allclose(table.accuracy, [result["metrics"][k]["accuracy"] for k in table.model])
        np.testing.assert_array_equal(table.correct.diff()[1:], (table.corrected - table.newly_wrong)[1:])
        assert (folder / "progressive.pdf").is_file()
        ranked = pd.read_excel(folder / "ablation.xlsx", sheet_name="Accuracy_order")
        assert ranked.accuracy.is_monotonic_increasing and sorted(ranked.step) == list(range(1, 8))
        assert "delta_auroc" not in ranked
    assert (pub / "internal.xlsx").is_file()
    extended = pd.read_excel(folder / "ablation.xlsx", sheet_name="T05_extended")
    assert len(extended) == 15 and {
        "no_pilot",
        "no_pilot_mri",
        "flat_1",
        "flat_025",
        "ot_1",
        "ot_025",
    } <= set(extended.model)
    assert (
        pd.read_excel(pub / "internal.xlsx", sheet_name="T05_extended").model.tolist()
        == extended.model.tolist()
    )
    assert len(pd.read_excel(pub / "internal.xlsx", sheet_name="S_ranking_strength")) == 12
    assert read_json(root / "results/pact/latest_ablation.json")["sha256"] == file_hash(
        folder / "ablation.xlsx"
    )
    uni = pd.read_csv(pub / "T02_unimodal.csv")
    multi = pd.read_csv(pub / "T03_multimodal.csv")
    assert list(uni.method) == ["MRI-only", "RNA-only"]
    assert set(uni.n) == set(multi.n) == {len(paired)}
    assert multi.groupby("group").size().to_dict() == {"A": 4, "B": 8}
    assert multi[multi.method == "PACT (Ours)"].group.tolist() == ["B"]
    for _, g in multi.groupby("group"):
        assert (g.best_auroc == (g.auroc == g.auroc.max())).all()
    from sklearn.metrics import roc_auc_score

    assert set(uni.estimator) == {"Logistic regression"}
    assert list(uni.model) == ["logistic", "rna_only"]
    conventional = pd.read_csv(pub / "S_unimodal_paired.csv").set_index("model")
    assert set(conventional.index) == {
        "logistic",
        "forest",
        "svm_rbf",
        "primary_only",
        "rna_only",
        "rna_svm_rbf",
        "rna_forest",
    }
    assert set(conventional.n) == {len(paired)}
    oof = pd.read_csv(folder / "oof.csv")
    for name in ("logistic", "primary_only", "svm_rbf", "forest"):
        g = oof[(oof.model == name) & oof.patient_id.isin(paired)]
        assert conventional.loc[name, "auroc"] == pytest.approx(
            roc_auc_score(g.true_label, g.predicted_probability)
        )
    assert uni.iloc[0].auroc == pytest.approx(conventional.loc["logistic", "auroc"])
    control = multi[multi.method == "MRI-only control (adaptive RBF)"].iloc[0]
    assert control.auroc == pytest.approx(conventional.loc["primary_only", "auroc"])
    assert "Adapted Rank Transfer" in set(multi[multi.group == "B"].method)
    fusion = pd.read_csv(pub / "S_fusion_vs_unimodal.csv")
    assert len(fusion) == 4 and set(fusion.reference) == {"ef_complete", "lf_complete"}
    for r in fusion.itertuples():
        method = "Adapted Early Fusion" if r.reference == "ef_complete" else "Adapted Late Fusion"
        base = "logistic" if r.model == "logistic" else "rna_only"
        assert r.n == len(paired)
        assert r.delta_auc == pytest.approx(
            multi[(multi.group == "A") & (multi.method == method)].iloc[0].auroc
            - conventional.loc[base, "auroc"]
        )
    gaps = pd.read_csv(pub / "S_inference_gap.csv")
    assert set(gaps.model) == {"ef", "lf", "moe", "mkd"}
    for r in gaps.itertuples():
        assert r.reference == r.model + "_complete"
        assert r.n == len(paired)
    comparison = pd.read_csv(pub / "S_paired_statistics.csv")
    assert {"rna_svm_rbf_complete", "rna_forest_complete", "rank_transfer", "primary_only"} <= set(
        comparison.model
    )
    full = pd.read_csv(pub / "T04_full.csv")
    assert len(full) == 8 and set(full.n) == {len(ids)}
    assert set(pd.read_csv(pub / "S_paired_only.csv").n) == {len(paired)}
    ablation = pd.read_csv(pub / "T05_ablation.csv")
    assert len(ablation) == 8 and ablation.method.is_unique
    np.testing.assert_allclose(
        ablation.full_minus_variant_auroc, result["metrics"]["pact"]["auroc"] - ablation.auroc, atol=1e-12
    )
    assert ablation.iloc[0].accuracy == pytest.approx(result["metrics"]["primary_only"]["accuracy"])
    assert set(result["publication"]["leaders"]["ablation"]["accuracy"]) == set(
        ablation[ablation.best_accuracy].method
    )
    assert ablation.iloc[:-1].holm.notna().all()
    assert ablation.iloc[-1].method == "Full PACT"
    sensitivity = pd.read_csv(pub / "T06_pairs.csv").set_index("percent")
    assert sensitivity.index.tolist() == [0, 10, 25, 50, 75, 100]
    assert sensitivity.loc[0, "pact"] == pytest.approx(result["metrics"]["primary_only"]["auroc"])
    assert sensitivity.loc[0, ["paired_kd", "mkd"]].isna().all()
    assert sensitivity.loc[100, "pact"] == pytest.approx(result["metrics"]["pact"]["auroc"])
    assert np.isnan(sensitivity.loc[10, "pact"])
    assert len(pd.read_csv(pub / "S_pathways.csv")) == n
    assert len(pd.read_csv(pub / "T07_pathways.csv")) == 8
    assert len(pd.read_csv(pub / "S_shuffle.csv")) == 19
    assert set(pd.read_csv(pub / "T08_external.csv").status) == {"not_run"}
    for prefix in (
        "F01",
        "F02",
        "F03",
        "F04",
        "F05",
        "F06",
        "F07",
        "F08",
        "S01",
        "S02",
        "S03",
        "S04",
        "S05",
        "S06",
        "S08",
        "S09",
    ):
        assert next(pub.glob(prefix + "*.pdf")).read_bytes().startswith(b"%PDF")
    access = read_json(folder / "folds/17_0/complete.json")["body"]["info"]["pact"]["substudies"]["access"]
    assert set(access["0"]) == set(donors)
    assert set(access["paired_only"]) == paired.intersection(folds[0]["fit"])
    for a, b in zip(["0", "10", "25", "50"], ["10", "25", "50", "75"], strict=True):
        assert set(access[a]) < set(access[b]) and set(access[b]).isdisjoint(folds[0]["test"])
    assert all(file_hash(folder / p) == v for p, v in result["checksums"].items())
    if width == 8:
        for fold in folds:
            saved = original(
                study,
                study.descriptors,
                fold,
                folder / "folds" / f"17_{fold['fold']}",
                read_json(folder / "protocol.json")["protocol"],
                tuple(k for k in run.FULL if k in expected),
                epochs=2,
            )
            assert set(saved["scores"]) == expected
    for key in ("paired_kd", "pact", "rank_transfer"):
        meta = read_json(folder / "folds/17_0/complete.json")["body"]["info"][key]
        assert set(meta["bank"]).isdisjoint(folds[0]["test"])
        for cut in meta.get("teacher_cuts", []):
            assert set(cut["fit"]).isdisjoint(cut["held"])

    monkeypatch.setattr(external, "audit", lambda cfg: ([{}] * 16, {}, root))
    monkeypatch.setattr(external, "choose_device", lambda cfg: "cpu")
    monkeypatch.setattr(
        external,
        "features",
        lambda *a: (
            [dict(patient_id=f"external-{i}", label=i % 2) for i in range(16)],
            rng.normal(size=(16, width)),
            [],
        ),
    )
    external.evaluate(cfg)
    t8 = pd.read_csv(next(folder.glob("external/*/T08_external.csv")))
    assert len(t8) == 8
    np.testing.assert_allclose(t8.delta_auroc, t8.external_auroc - t8.internal_auroc, atol=1e-12)
    assert next(folder.glob("external/*/S07_external.pdf")).is_file()
    assert read_json(next(folder.glob("external/*/summary.json")))["passed"] == 16
    (folder / "folds/17_0/pact.npz").write_bytes(b"invalid")
    with pytest.raises(DataError, match="checksum"):
        external.snapshot(cfg)


def test_fast_permutation():
    a = np.arange(32) / 32
    b = np.roll(a, 5)
    y = np.arange(len(a)) % 2
    assert permutation(y, a, b, 301) == permutation_test(y, a, b, 301)["p_value"]


def test_external_feature_contract(tmp_path):
    import torch
    from pact_gbm.models.mri_encoder import MRIEncoder
    from pact_gbm.config import ModelConfig, PreprocessingConfig
    from pact_gbm.smoke import create_fixture
    from pact_gbm.data.mri_preprocessing import preprocess

    root = tmp_path / "outputs/smoke"
    create_fixture(root, n_mri=2, n_gene_only=0)
    files = sorted(root.glob("TCGA-*/**/*.nii.gz"))
    paths = {
        k: next(f for f in files if f.name.endswith("_" + s + ".nii.gz"))
        for k, s in zip(("t1", "t1ce", "t2", "flair"), ("t1", "t1Gd", "t2", "flair"))
    }
    preprocess(paths, PreprocessingConfig(), root / "volume.npz")
    encoder = MRIEncoder(ModelConfig(feature_set="multiscale_contrast"), synthetic=True).eval()
    with np.load(root / "volume.npz") as data, torch.inference_mode():
        vector = external.encode(data["images"], encoder)
    assert vector.shape == (1997,) and np.isfinite(vector).all()


def test_external_metadata(tmp_path):
    import pandas as pd

    root = tmp_path / "outputs/smoke"
    pid = "UCSF-PDGM-0004"
    (root / pid).mkdir(parents=True)
    hashes = {}
    for suffix in ["T1", "T1c", "T2", "FLAIR"]:
        name = f"{pid}/{pid}_{suffix}.nii.gz"
        (root / name).touch()
        hashes[name] = "synthetic"
    record = {
        "ID": "UCSF-PDGM-004",
        "Age at MRI": 19,
        external.DIAGNOSIS: "Astrocytoma, IDH-wildtype",
        "Biopsy prior to imaging": "Yes",
    }
    rows = [record, {**record, "ID": pid + "_FU021d"}, {**record, "ID": "UCSF-PDGM-005", "Age at MRI": 17}]
    cases, excluded = external.select(pd.DataFrame(rows), root, hashes)
    assert len(cases) == 1 and cases[0]["label"] == 0 and len(excluded) == 2
    with pytest.raises(DataError, match="Duplicate"):
        external.select(pd.DataFrame([record, {**record, "ID": pid}]), root, hashes)


def test_occlusion_replay(tmp_path, monkeypatch):
    import torch
    from pact_gbm.config import Config
    from pact_gbm.models import mri_encoder
    from pact_gbm.data.manifests import write_manifest
    from pact_gbm.utils.hashing import array_hash
    from pact_gbm.utils.io import save_npz, write_json
    from pact_transfer.diagnostics import image_sensitivity

    root = tmp_path / "outputs/smoke"
    cfg = Config(project_root=str(root))
    cfg.model.device = "cpu"
    folder = root / "folds/17_0"
    pid = "synthetic"
    images = np.ones((16, 4, 224, 224), dtype=np.float32)
    path = root / "images.npz"
    save_npz(path, images=images)
    write_manifest(
        cfg.derived / "manifests/patients.json", [dict(patient_id=pid, prepared_path=str(path), label=0)], {}
    )
    write_json(root / "splits.json", dict(folds=[dict(seed=17, test=[pid])]))
    write_json(root / "protocol.json", dict(descriptors={pid: array_hash(np.array([1.0]))}))
    write_json(folder / "complete.json", dict(body=dict(scores=dict(pact=[0.5]))))
    save_npz(
        folder / "pact.npz",
        center=np.ones(1),
        scale=np.ones(1),
        projection=np.ones((1, 1)),
        offset=np.zeros(1),
        head=np.ones(1),
        bias=0.0,
    )
    monkeypatch.setattr(mri_encoder, "MRIEncoder", lambda *a: torch.nn.Identity())
    monkeypatch.setattr(external, "encode", lambda x, e: np.array([x.mean()], dtype=float))
    image_sensitivity(cfg, root, [folder])
    data = read_json(root / "explanation/provenance.json")[0]
    assert data["group"] == "FP" and np.all(np.asarray(data["delta"]) > 0)
