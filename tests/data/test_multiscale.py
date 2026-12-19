"""Synthetic-only checks for the exploratory MRI comparison."""

import numpy as np
import pandas as pd
import pytest
import torch

from pact_gbm.data.multiscale import inputs, read_one
from pact_gbm.evaluation.internal import accuracy_summary
from pact_gbm.exceptions import DataError
from pact_gbm.models.mri_encoder import contrast_descriptors
from pact_gbm.models.pact import MRIExport
from pact_gbm.models.registry import build_model
from pact_gbm.runner import parser, execute
from pact_gbm.training.design import configured, selection_key, development, directory
from pact_gbm.training.study import Study
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import read_json, save_npz, write_json


def test_scope_and_budget():
    def dry(*args):
        return execute(parser().parse_args([*args, "--dry-run"]))

    full = dry("internal", "--multiscale")
    assert full["fits"] == 2400 and full["compare_mri_features"]
    assert dry("internal", "--multiscale", "--one-seed")["fits"] == 480
    assert not dry("cache-multiscale")["writes"]
    with pytest.raises(DataError):
        dry("internal", "--multiscale", "--budget", "1")


def test_descriptors_include_enhancement_and_asymmetry():
    x = torch.ones(2, 4, 8, 8)
    x[1] = 0
    x[0, 1, :4, :] = 4
    features = contrast_descriptors(x)
    assert features.shape == (2, 32) and torch.isfinite(features).all()
    assert not features[1].any()
    assert features[0, 0] == 1.5 and features[0, 4] == 3 and features[0, 16] == 0.5
    torch.testing.assert_close(features, contrast_descriptors(x.flip(-2)))


def test_multiscale_cache_and_inference(config):
    config.experiments.compare_mri_features = True
    config.experiments.budget = 3
    config.training.fixed_epochs = True
    config.model.standardize_features = True
    config.model.feature_set = "multiscale_contrast"
    model = build_model(config, "pact_gbm").eval()
    x = torch.randn(3, 4, 64, 64)
    with torch.no_grad():
        f = model.mri.slice_features(x)
        assert f.shape == (3, 928)
        torch.testing.assert_close(f[:, :512], model.mri.backbone(x))
    study = Study.__new__(Study)
    study.features = {"p": np.zeros((16, 512), np.float32)}
    study.extra_features = {"p": np.random.randn(16, 928).astype("float32")}
    for name, width in [("final", 512), ("multiscale", 896), ("multiscale_contrast", 928)]:
        cfg = configured(config, dict(feature_set=name))
        assert study.x(["p"], cfg).shape == (1, 16, width)
    features = torch.randn(5, 16, 928)
    model.mri.fit_features(features[:3])
    before = model.mri.feature_mean.clone()
    rep = model.mri.encode_cached(features[3:])
    torch.testing.assert_close(rep.slice_attention.sum(1), torch.ones(2))
    assert (rep.slice_attention >= 1 / 32).all()
    deploy = MRIExport(model).eval()
    torch.testing.assert_close(
        deploy.predict_mri(features=features[3:])["logits"],
        model.predict_mri(features=features[3:])["logits"],
    )
    torch.testing.assert_close(before, model.mri.feature_mean)
    with pytest.raises(DataError):
        model.predict_mri(features=features[:, :, :512])


def test_cache_rejects_untrusted_sources(config):
    with pytest.raises(DataError):
        inputs(config, "x", {"is_external": True})
    path = config.path("outputs/smoke/features.npz")
    save_npz(path, features=np.zeros((16, 928), np.float32))
    expected = dict(patient_id="p", prepared_hash="a")
    write_json(path.with_suffix(".json"), dict(inputs=expected, sha256=file_hash(path)))
    assert read_one(path, expected).shape == (16, 928)
    with pytest.raises(DataError):
        read_one(path, dict(expected, prepared_hash="b"))


def test_selection_is_matched_and_uses_only_inner_folds(config, monkeypatch):
    config.experiments.compare_mri_features = True
    config.experiments.budget = 3
    config.model.standardize_features = True
    config.training.fixed_epochs = True
    study = Study.__new__(Study)
    study.root = config.path("outputs/smoke")
    study.cfg = config
    study.fingerprint = "fixture"
    study.records = {str(i): dict(label=i % 2) for i in range(6)}
    inner = [dict(fold=0, fit=list("01"), test=list("23")), dict(fold=1, fit=list("23"), test=list("01"))]
    study.plan = dict(folds=[dict(seed=17, fold=0, fit=list("0123"), test=list("45"), inner=inner)])

    def fit(cfg, method, seed, fit, val, run):
        assert sorted(fit + val) == list("0123")
        if method == "pact_gbm":
            assert cfg.model.feature_set == "multiscale"
        return dict(
            val=val,
            p=[0.1, 0.9] if cfg.model.feature_set == "multiscale" else [0.9, 0.1],
            selected=2,
            run=str(run),
        )

    monkeypatch.setattr(study, "fit", fit)
    development(study, ["pact_gbm"], tune_only=True)
    outer = directory(study) / "17_0"
    for method, k in [("pact_gbm", 1), ("adapted_mm_moe", 3)]:
        choice = read_json(outer / method / "selection.json")
        assert len(choice["trials"]) == k and choice["best"]["params"]["feature_set"] == "multiscale"
    options = [dict(auroc=0.8, balanced=0.7, brier=0.1), dict(auroc=0.7, balanced=0.8, brier=0.1)]
    assert max(options, key=lambda r: selection_key(r, True)) == options[1]
    assert max(options, key=lambda r: selection_key(r, False)) == options[0]


def test_observed_accuracy_is_not_a_guarantee():
    frame = pd.DataFrame(dict(y=[1] * 111, decision=[1] * 98 + [0] * 13))
    summary = accuracy_summary(frame, [0.79, 0.89])
    first, second = summary["targets"]
    assert first["required_correct"] == 98 and first["observed_reached"]
    assert not first["lower_bound_reached"]
    assert second["required_correct"] == 100 and not second["observed_reached"]
