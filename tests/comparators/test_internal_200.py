"""Regression checks for the internal-only training and reporting profile."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from pact_gbm.evaluation import internal
from pact_gbm.exceptions import DataError
from pact_gbm.models.pact import MRIExport
from pact_gbm.models.registry import build_model
from pact_gbm.runner import execute, parser
from pact_gbm.training.design import directory
from pact_gbm.training.engine import train_one_epoch
from pact_gbm.training.study import Study
from pact_gbm.utils.io import write_json


def test_internal_scope():
    def plan(*args):
        return execute(parser().parse_args(["internal", "--dry-run", *args]))

    full = plan()
    assert full["seeds"] == [17, 31, 47, 61, 89]
    assert (full["epochs"], full["image_only_epochs"], full["fits"]) == (200, 10, 1500)
    assert len(set(full["methods"])) == 15
    assert plan("--one-seed")["fits"] == 300
    assert plan("--report-only")["fits"] == 0
    with pytest.raises(DataError):
        plan("--config", "configs/default.yaml")


@pytest.mark.parametrize("method", ["late_logits", "dense_attention", "pact_gbm"])
def test_fit_only_and_export(config, method):
    config.model.standardize_features = True
    model = build_model(config, method).eval()
    fit = torch.randn(4, 16, 512)
    fit[:, :, 0] = 5
    model.mri.fit_features(fit)
    mean = fit.mean(dim=(0, 1))
    torch.testing.assert_close(model.mri.feature_mean, mean)
    assert model.mri.feature_scale[0] == 1
    test = torch.randn(2, 16, 512) + 2
    scores = torch.randn(2, 50)
    scores[0] = torch.nan
    joint = model.forward_train(dict(features=test, scores=scores, mask=torch.isfinite(scores)))
    assert torch.isfinite(joint["logits"]).all()
    logits = model.predict_mri(features=test)["logits"]
    torch.testing.assert_close(model.mri.feature_mean, mean)
    saved = MRIExport(model).eval()
    torch.testing.assert_close(saved.predict_mri(features=test)["logits"], logits)
    if method == "dense_attention":
        torch.testing.assert_close(joint["logits"][0], logits[0])
        joint["logits"].sum().backward()
        assert model.fusion.identity.grad.abs().sum() > 0
    if method == "late_logits":
        g = model.gene(scores, torch.isfinite(scores))
        torch.testing.assert_close(joint["logits"][1], ((logits + model.fusion.expression(g)) / 2)[1])


def test_mri_only_to_joint_transition(config):
    config.training.image_only_epochs = 10
    config.training.max_epochs = 200
    config.training.fixed_epochs = True
    config.training.mask_probability = 0
    config.training.auxiliary_ramp = 0
    model = build_model(config, "pact_gbm")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    ids = list("abcd")
    y = np.array([0, 1, 0, 1])
    x = np.random.randn(4, 16, 512).astype("float32")
    mask = np.ones((4, 50), bool)
    bank = SimpleNamespace(
        targets=np.ones((4, 50)),
        mask=mask,
        weights=np.full(50, 0.02),
        confidence=np.ones(4),
        paired=np.array([True, True, False, False]),
        scores=np.random.randn(2, 50),
        score_mask=mask[:2],
    )

    def step(epoch):
        return train_one_epoch(
            model, optimizer, config, 17, epoch, ids, y, x, ids[:2], y[:2], bank, torch.device("cpu")
        )

    early = step(9)
    assert early["image_only_phase"] and early["loss"] == early["ce_mri"]
    assert early["ce_gene"] is early["ce_joint"] is None
    assert all(p.grad is None for p in [*model.aux.parameters(), *model.gene.parameters()])
    joint = step(10)
    assert not joint["image_only_phase"] and min(joint["pair"], joint["unpaired"]) > 0
    expected = (
        joint["ce_mri"]
        + joint["ce_gene"]
        + joint["ce_joint"]
        + 0.1 * joint["pair"]
        + 0.05 * joint["unpaired"]
    )
    assert joint["loss"] == pytest.approx(expected, abs=1e-6)


def test_fixed_budget_resume_and_history(config, tmp_path, monkeypatch):
    tr = config.training
    tr.fixed_epochs, tr.image_only_epochs, tr.max_epochs, tr.patience = True, 1, 3, 1
    config.model.standardize_features = True
    study = Study.__new__(Study)
    study.root = tmp_path / "outputs/smoke"
    study.cfg = config
    study.fingerprint = study.code = "fixture"
    study.env = {}
    ids = list("abcdefgh")
    study.records = {pid: {"label": j % 2} for j, pid in enumerate(ids)}
    cut = dict(fold=0, fit=ids[:6], test=ids[6:])
    study.plan = dict(ids=ids, genes=[], folds=[dict(seed=17, fold=0, inner=[cut])])
    study.features = dict(zip(ids, np.random.randn(8, 16, 512).astype("float32")))
    study.device = torch.device("cpu")
    study.rna = {pid: (np.random.randn(50), np.ones(50, bool)) for pid in ids}
    base = directory(study) / "17_0/pact_gbm"
    run = base / "candidate/0"

    def constant_validation(model, x, y, device):
        return np.zeros(len(y)), dict(loss=0.7, accuracy=0.5, auroc=0.5)

    monkeypatch.setattr("pact_gbm.training.study.evaluate", constant_validation)
    args = (config, "pact_gbm", 17, cut["fit"], cut["test"], run)
    result = study.fit(*args)
    assert result["epochs"] == result["selected"] == 3
    assert result["feature_fit_ids"] == cut["fit"]
    (run / "complete.json").rename(run / "incomplete.json")
    assert study.fit(*args)["p"] == result["p"]
    write_json(base / "selection.json", dict(best=dict(jobs=[str(run)])))
    h = internal.selected_histories(study)
    assert h.epoch.tolist() == [1, 2, 3]
    h.iloc[:2].to_csv(run / "history.csv", index=False)
    with pytest.raises(DataError):
        internal.selected_histories(study)


def test_threshold_must_come_from_inner_predictions(config, tmp_path):
    study = Study.__new__(Study)
    study.root = tmp_path / "outputs/smoke"
    study.fingerprint = "threshold"
    study.records = {i: {"label": int(i) % 2} for i in "0123"}
    cuts = [dict(fit=list("23"), test=list("01")), dict(fit=list("01"), test=list("23"))]
    study.plan = dict(folds=[dict(seed=17, fold=0, fit=list("0123"), inner=cuts)])
    base = directory(study) / "17_0/mri_only"
    jobs = []
    for i, cut in enumerate(cuts):
        run = base / "candidate" / str(i)
        jobs.append(str(run))
        write_json(
            run / "complete.json",
            dict(
                fit=cut["fit"], val=cut["test"], p=[0.2, 0.6], config_hash="fixed", method="mri_only", seed=17
            ),
        )
    write_json(base / "selection.json", dict(best=dict(jobs=jobs, threshold=0.6)))
    path = base / "refit/complete.json"
    write_json(path, dict(threshold=0.6, config_hash="fixed"))
    internal.check_thresholds(study, ["mri_only"])
    write_json(path, dict(threshold=0.5, config_hash="fixed"))
    with pytest.raises(DataError, match="threshold"):
        internal.check_thresholds(study, ["mri_only"])


def test_confusion_uses_votes_roc_uses_probabilities(monkeypatch, tmp_path):
    curves = {}

    def capture(fig, path, data, info):
        curves[path.name] = data
        internal.plt.close(fig)

    monkeypatch.setattr(internal, "save_figure", capture)
    d = pd.DataFrame({"y": [0, 0, 1, 1], "p": [0.1, 0.2, 0.3, 0.4], "decision": [0, 0, 1, 0]})
    frames = dict.fromkeys(internal.LABELS, d)
    report = internal.performance(frames, tmp_path / "outputs/smoke", {})
    assert (report.accuracy == 0.75).all()
    assert (curves["roc"].auroc == 1).all()
    assert curves["confusion_matrix"].iloc[0].fn == 1
    rows = internal.pairing_summary(SimpleNamespace(rna={0: True, 1: True, 2: True}), {"pact_gbm": d})
    assert rows[0]["auroc"] == 1
    assert rows[1]["auroc"] is rows[1]["specificity"] is None
    assert rows[1]["reason"] == "single_class_subgroup"
