"""Spatial MRI tests on synthetic fixtures only."""

import numpy as np
import pandas as pd
import pytest
import torch

from pact_gbm.config import load_config
from pact_gbm.data.manifests import write_manifest
from pact_gbm.data.multiscale import cache_dir, inputs
from pact_gbm.data.spatial import extract_spatial, load_spatial, spatial_dir
from pact_gbm.evaluation.internal import accuracy_summary, verify_spatial_trial
from pact_gbm.exceptions import DataError
from pact_gbm.models.pact import MRIExport
from pact_gbm.models.registry import build_model
from pact_gbm.models.spatial import SPATIAL_SETS, local_descriptors, patient_descriptors
from pact_gbm.runner import execute, parser
from pact_gbm.training.design import configured, feature_candidates, select
from pact_gbm.training.operating_point import CHECKPOINTS
from pact_gbm.training.engine import mask_training_features
from pact_gbm.training.study import Study
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import save_npz, write_json


def test_spatial_cli_and_target():
    def dry(*args):
        return execute(parser().parse_args([*args, "--dry-run"]))

    assert not dry("cache-spatial")["writes"]
    core = dry("internal", "--spatial", "--core")
    assert core["fits"] == 350 and core["epochs"] == 200 and core["spatial_features"]
    assert dry("internal", "--spatial")["fits"] == 2400
    assert dry("internal", "--spatial", "--core", "--report-only")["fits"] == 0
    cfg = load_config("configs/internal_spatial.yaml")
    assert feature_candidates(cfg) == ("multiscale_contrast", *SPATIAL_SETS)
    with pytest.raises(DataError):
        configured(cfg, dict(feature_set="final"))
    for n in (94, 95):
        frame = pd.DataFrame(dict(y=np.ones(111), decision=[1] * n + [0] * (111 - n)))
        target = accuracy_summary(frame, [n / 111], targets=(85, 88, 90))["targets"][0]
        assert target["required_correct"] == 95 and target["observed_reached"] == (n == 95)


def test_spatial_inner_scores_never_read_outer_labels(tmp_path, monkeypatch):
    cfg = load_config("configs/internal_spatial.yaml")
    study = Study.__new__(Study)
    study.cfg = cfg
    study.records = {i: dict(label=int(i) % 2) for i in "0123"}
    fold = dict(
        seed=17,
        fit=list("0123"),
        test=["no-label"],
        inner=[dict(fold=0, fit=list("01"), test=list("23")), dict(fold=1, fit=list("23"), test=list("01"))],
    )
    base = tmp_path / "outputs/smoke/trials"

    def fit(candidate, method, seed, fit, val, path):
        p = [0.1, 0.9] if candidate.model.feature_set == "spatial" else [0.45, 0.55]
        trace = {str(t): p for t in CHECKPOINTS}
        meta = dict(
            fit=fit,
            val=val,
            seed=seed,
            method=method,
            p=p,
            run=str(path),
            config_hash=object_hash(candidate.as_dict()),
            validation_trace=trace,
            trace_hash=object_hash(trace),
        )
        write_json(path / "complete.json", meta)
        return meta

    monkeypatch.setattr(study, "fit", fit)
    choice = select(
        study, fold, "adapted_mm_moe", cfg, [dict(feature_set=name) for name in feature_candidates(cfg)], base
    )
    assert choice["params"]["feature_set"] == "spatial"
    verify_spatial_trial(study, base, "adapted_mm_moe", fold, choice)
    with pytest.raises(DataError, match="metrics"):
        verify_spatial_trial(study, base, "adapted_mm_moe", fold, dict(choice, brier=0.999))


def test_same_intensity_histogram_different_local_contrast():
    x = torch.ones(3, 4, 56, 56)
    x[0, 1, :28, :28] = 4
    x[1, 1, ::2, ::2] = 4
    x[2] = 0
    f = local_descriptors(x)
    assert f.shape == (3, 97) and torch.isfinite(f).all() and not f[2].any()
    assert x[0, 1].mean() == x[1, 1].mean()
    # Channel 4 is T1ce - T1. The first four peaks lie fully inside the compact region.
    assert f[0, 12 + 4].item() == pytest.approx(3.0)
    assert f[1, 12 + 4].item() == pytest.approx(0.75)
    torch.testing.assert_close(f, local_descriptors(x.flip(-2)), rtol=1e-5, atol=1e-5)
    x[0, 0, 0, 0] = float("nan")
    with pytest.raises(DataError):
        local_descriptors(x)


@pytest.mark.parametrize("name", SPATIAL_SETS)
def test_spatial_mask_fit_gradients_and_export(config, name):
    config.model.feature_set = name
    config.model.standardize_features = True
    model = build_model(config, "pact_gbm").eval()
    x = torch.randn(5, 16, 1025)
    x[:, :, -1] = 0.01
    x[:, 3:7, -1] = 0.6
    model.mri.fit_features(x[:3])
    torch.testing.assert_close(model.mri.feature_mean[:-1], x[:3, 3:7, :-1].mean((0, 1)))
    before = model.mri.feature_mean.clone()
    modified = x.clone()
    modified[:, :3, :-1] = 1000.0
    assert np.array_equal(
        patient_descriptors(config, x.numpy()), patient_descriptors(config, modified.numpy())
    )
    augmented = mask_training_features(x, before, 17, 2, 0, spatial=True)
    torch.testing.assert_close(augmented[:, :, -1], x[:, :, -1])
    rep = model.mri.encode_cached(x[3:])
    assert not rep.slice_attention[:, :3].any()
    torch.testing.assert_close(rep.slice_attention.sum(1), torch.ones(2))
    pred = model.predict_mri(features=x[3:])["logits"]
    torch.testing.assert_close(pred, model.predict_mri(features=modified[3:])["logits"])
    deploy = MRIExport(model).eval()
    torch.testing.assert_close(pred, deploy.predict_mri(features=x[3:])["logits"])
    model.forward_train({"features": x[3:]})["aux"].square().mean().backward()
    assert model.mri.local_head.weight.grad.abs().sum() > 0
    assert not any(p.grad is not None for p in model.mri.backbone.parameters())
    torch.testing.assert_close(before, model.mri.feature_mean)
    with pytest.raises(DataError):
        model.predict_mri(features=torch.zeros_like(x[3:]))


def test_spatial_cache_resume_corruption_and_direct_forward(config):
    config.experiments.spatial_features = True
    config.model.feature_set = "spatial"
    config.model.standardize_features = True
    model = build_model(config, "pact_gbm").eval()
    images = torch.randn(16, 4, 224, 224)
    pid = "fixture"
    path = config.derived / "images.npz"
    save_npz(path, images=images.numpy())
    write_json(
        path.with_suffix(".json"),
        dict(
            tensor_hash=file_hash(path),
            config_hash=object_hash(config.as_dict()["preprocessing"]),
            qc_status="passed",
            segmentation_used_for_input=False,
            source_hashes={},
            sequence_order=["t1", "t1ce", "t2", "flair"],
        ),
    )
    record = dict(
        patient_id=pid, is_external=False, qc_status="passed", prepared_path=str(path), volume_hashes={}
    )
    write_manifest(config.derived / "manifests/patients.json", [record], {})
    base = cache_dir(config) / "fixture.npz"
    direct = model.mri.encode_images(images[None])[0]
    save_npz(base, features=direct[:, :928].numpy())
    write_json(base.with_suffix(".json"), dict(inputs=inputs(config, pid, record), sha256=file_hash(base)))
    plan = dict(ids=[pid])
    assert extract_spatial(config, plan)["created"] == 1
    assert extract_spatial(config, plan)["created"] == 0
    study = Study.__new__(Study)
    study.extra_features = load_spatial(config, {pid: record}, [pid])
    cached = torch.from_numpy(study.x([pid], config))
    torch.testing.assert_close(direct, cached[0])
    assert model.predict_mri(features=cached)["logits"].shape == (1, 2)
    config.model.feature_set = "multiscale_contrast"
    assert study.x([pid], config).shape == (1, 16, 928)
    (spatial_dir(config) / "fixture.npz").write_bytes(b"corrupt")
    with pytest.raises(DataError, match="spatial"):
        load_spatial(config, {pid: record}, [pid])
    assert extract_spatial(config, plan)["created"] == 1
