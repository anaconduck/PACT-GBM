import inspect
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from pact_gbm.runner import parser, COMMANDS
from pact_gbm.training.study import partition, youden, Study
from pact_gbm.training.design import candidates, SPACE, TRANSFER
from pact_gbm.evaluation.manuscript import align, verify, summary
from pact_gbm.transfer.target_bank import build_targets
from pact_gbm.exceptions import DataError
from pact_gbm.models.registry import build_model
from pact_gbm.data.pathway_scoring import mean_expression_scores


def test_all_commands_help_and_dry(capsys):
    for c in COMMANDS:
        with pytest.raises(SystemExit) as end:
            parser().parse_args([c, "--help"])
        assert end.value.code == 0
        args = parser().parse_args([c, "--dry-run"] + (["--locked"] if c == "external" else []))
        assert args.dry_run


def test_stratification_fallback_and_duplicate():
    ids = list("abcdefghij")
    records = {i: dict(label=j % 2, subtype=i, rna_sample_id=i) for j, i in enumerate(ids)}
    folds = list(partition(ids, records, 5, 17))
    assert all(f["strata"] == "binary_pair" for f in folds)
    assert sorted(sum([f["test"] for f in folds], [])) == ids
    with pytest.raises(DataError):
        list(partition(ids + ids, records, 5, 17))


def test_threshold_higher_optimum():
    assert youden([1, 0, 1, 0], [0.8, 0.7, 0.6, 0.1]) == 0.8
    for space in [SPACE, TRANSFER]:
        options = candidates(space, 20, 17)
        assert len(set(map(str, options))) == 20
        assert options == candidates(space, 20, 17)


def test_nested_hiding_and_shuffle(config):
    ids = [str(i) for i in range(24)]
    rng = np.random.default_rng(81)
    x = rng.normal(size=(24, 16, 512))
    y = np.arange(24) % 2
    rna = rng.normal(size=(26, 50))

    def bank(method):
        return build_targets(
            config, method, 17, ids, y, x, ids + ["x", "y"], np.r_[y, 0, 1], rna, np.ones_like(rna, bool)
        )

    config.experiments.anchor_fraction = 0.5
    a = bank("pact_gbm")
    rna[np.flatnonzero(~a.paired)] += 999
    b = bank("pact_gbm")
    assert a.metadata["key"] == b.metadata["key"]
    assert set(a.metadata["rna_fit_ids"]) == set(a.metadata["anchor_ids"]) | {"x", "y"}
    config.experiments.anchor_fraction = 0.75
    c = bank("pact_gbm")
    assert set(a.metadata["anchor_ids"]) < set(c.metadata["anchor_ids"])
    shuffled = bank("within_class_gene_shuffle")
    np.testing.assert_array_equal(shuffled.scores, c.scores)
    assert shuffled.metadata["moved"] == 18
    for fold in shuffled.metadata["reliability"]["inner_folds"]:
        genes = shuffled.metadata["rna_fit_ids"]
        assert {
            genes[shuffled.metadata["shuffle_permutation"][genes.index(i)]] for i in fold["heldout_ids"]
        } == set(fold["heldout_ids"])


def test_joint_never_sends_lookalike_or_label(config):
    from pact_gbm.training.engine import train_one_epoch

    model = build_model(config, "adapted_mm_moe")
    config.training.mask_probability = 0
    original = model.forward_train
    observations = []

    def trace(batch):
        assert set(batch) <= {"features", "scores", "mask"}
        if "features" in batch and "scores" in batch:
            observations.extend(zip(batch["features"][:, 0, 0].tolist(), batch["scores"][:, 0].tolist()))
        return original(batch)

    model.forward_train = trace
    x = np.broadcast_to(np.arange(4, dtype=np.float32)[:, None, None], (4, 16, 512))
    z = np.zeros((4, 50))
    bank = SimpleNamespace(
        scores=np.repeat([[2.0], [0.0], [7.0]], 50, axis=1),
        score_mask=np.ones((3, 50), bool),
        mask=z.astype(bool),
        targets=z,
        weights=z[0],
        confidence=np.zeros(4),
        paired=np.zeros(4, bool),
    )
    train_one_epoch(
        model,
        torch.optim.AdamW(model.parameters()),
        config,
        17,
        0,
        list("abcd"),
        np.array([0, 0, 1, 1]),
        x,
        list("cah"),
        np.array([1, 0, 0]),
        bank,
        torch.device("cpu"),
    )
    assert sorted(observations) == [(0, 0), (2, 2)]
    with pytest.raises(TypeError):
        model.predict_mri(features=torch.ones(1, 16, 512), label=1)


def test_reporting_rejects_prediction_tampering():
    raw = pd.DataFrame(
        dict(
            patient_id=list("abcd"),
            seed=17,
            true_label=[0, 0, 1, 1],
            predicted_probability=[0.1, 0.6, 0.7, 0.9],
            predicted_label=[0, 1, 1, 1],
            threshold=0.5,
        )
    )
    d = align(raw, list("abcd"), [17])
    met, _ = summary(d, 100)
    assert met["accuracy"] == 0.75 and met["auroc"] == 1 and met["balanced_accuracy"] == 0.75
    assert met["brier"] == pytest.approx((0.01 + 0.36 + 0.09 + 0.01) / 4)
    verify(d, met)
    with pytest.raises(DataError):
        verify(d, dict(met, accuracy=0.99))
    with pytest.raises(DataError):
        align(pd.concat([raw, raw]), list("abcd"), [17])
    raw.loc[0, "predicted_label"] = 1
    with pytest.raises(DataError):
        align(raw, list("abcd"), [17])


def test_mean_pathway():
    a, m, _ = mean_expression_scores(np.array([[3.0, 4.0, 20.0]]), list("abc"), {"one": set("ac")}, 2)
    assert a[0, 0] == 11.5 and m[0, 0]


def test_no_simulation_input():
    root = Path(inspect.getfile(Study)).parents[1]
    for folder in ("training", "data", "losses", "models", "transfer"):
        for file in (root / folder).glob("*.py"):
            assert "reference_targets" not in file.read_text()


def test_nested_resume_and_changed_input(config, tmp_path):
    study = Study.__new__(Study)
    study.code = "fixture"
    study.env = {}
    ids = list("abcdefgh")
    study.records = {i: {"label": j % 2} for j, i in enumerate(ids)}
    study.plan = dict(ids=ids, genes=[])
    study.features = dict(zip(ids, np.random.randn(8, 16, 512).astype("float32")))
    study.device = torch.device("cpu")
    study.rna = {}
    run = tmp_path / "outputs/smoke/job"
    args = (config, "mri_only", 17, ids[:6], ids[6:], run)
    a = study.fit(*args)
    b = study.fit(*args)
    assert a["p"] == b["p"]
    (run / "complete.json").rename(run / "interrupted.json")
    c = study.fit(*args)
    assert c["p"] == a["p"]
    study.features["a"][:] = 0
    with pytest.raises(DataError):
        study.fit(*args)


def test_locked_external_once(config, tmp_path, monkeypatch):
    from pact_gbm.training import locking
    from pact_gbm.utils.hashing import file_hash
    from pact_gbm.utils.io import write_json
    from pact_gbm.evaluation.manuscript import classification

    root = tmp_path / "outputs/smoke/locked"
    config.data.external_manifest = "fixture"
    config.experiments.seeds = [17, 29, 43]
    ids = ["e0", "e1", "e2", "e3"]
    records = {i: dict(is_external=True, qc_status="passed") for i in ids}
    study = SimpleNamespace(
        root=root,
        fingerprint="fixture",
        records=records,
        device=torch.device("cpu"),
        y=lambda items: np.array([int(i[-1]) % 2 for i in items]),
        cfg=config,
        plan=dict(hash="split"),
    )
    folder = locking.directory(study)
    runs = []
    for seed in config.experiments.seeds:
        run = folder / str(seed)
        run.mkdir(parents=True)
        check = run / "best.pt"
        check.write_bytes(b"test-only")
        runs.append(dict(run=str(run), seed=seed, checkpoint_hash=file_hash(check), config_hash="cfg"))
    lock = folder / "lock.json"
    write_json(
        lock, dict(fingerprint="fixture", models={"mri_only": dict(params={}, threshold=0.6, runs=runs)})
    )
    write_json(root / "locked.json", dict(path=str(lock), sha256=file_hash(lock)))
    monkeypatch.setattr(locking, "guard", lambda c: dict(external="PASS", counts=[dict(total=4)]))
    monkeypatch.setattr(locking, "restore", lambda model, path: None)
    monkeypatch.setattr(locking, "load_features", lambda *a: np.zeros((4, 16, 512), np.float32))
    called = []

    def fake_predict(model, x, device):
        called.append(1)
        return np.column_stack([np.zeros(4), np.array([0, 1, -1, 2]) + len(called) * 0.01])

    monkeypatch.setattr(locking, "predict", fake_predict)
    receipt = locking.external(study)
    assert locking.external(study) == receipt and len(called) == 3
    assert len(classification(study, root / "tables", external=True)["mri_only"]) == 4
    (folder / "external/mri_only.csv").write_text("modified")
    with pytest.raises(DataError):
        locking.external(study)
