from pathlib import Path

import numpy as np
import torch

from pact_gbm.config import (
    Config,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    PreprocessingConfig,
    TrainingConfig,
)
from pact_gbm.data.datasets import load_features
from pact_gbm.data.manifests import read_manifest
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.exceptions import DataError, UnavailableError
from pact_gbm.models.pact import MRIExport, PACTModel
from pact_gbm.training.checkpoints import load_checkpoint
from pact_gbm.training.engine import predict, prediction_frame
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import atomic_path, read_json, save_torch, write_json


def config_from_dict(obj: dict) -> Config:
    values = dict(obj)
    for name, cls in [
        ("data", DataConfig),
        ("model", ModelConfig),
        ("preprocessing", PreprocessingConfig),
        ("training", TrainingConfig),
        ("experiments", ExperimentConfig),
    ]:
        values[name] = cls(**values[name])
    return Config(**values)


def load_trained(run: Path):
    if (run / "complete.json").exists():
        from pact_gbm.training.study import restore

        info = read_json(run / "complete.json")
        cfg = config_from_dict(info["config"])
        cfg.validate()
        if cfg.synthetic or info["checkpoint_hash"] != file_hash(run / "best.pt"):
            raise DataError("Research checkpoint integrity error")
        model = PACTModel(cfg.model, cfg.path(cfg.model.weights), info["method"])
        restore(model, run / "best.pt")
        info.update(synthetic=False, calibration={"temperature": 1.0, "status": "disabled"})
        return model, info, cfg
    info = read_json(run / "run.json")
    checkpoint = load_checkpoint(run / "best.pt")
    if file_hash(run / "best.pt") != info["checkpoint_hash"]:
        raise DataError("Trained checkpoint hash mismatch")
    config = config_from_dict(info["config"])
    # All backbone weights are included; initialization never downloads or reads patient data.
    model = PACTModel(config.model, None, info["method"], synthetic=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), info, config


def evaluate(run: Path, cohort: str) -> dict:
    if (run / "complete.json").exists():
        raise DataError("Use run.py report for nested OOF or external --locked for a frozen ensemble")
    model, info, config = load_trained(run)
    if info["method"] == "gene_only":
        if cohort != "internal":
            raise UnavailableError("gene_only is not an MRI-only external comparator")
        return info["metrics_uncalibrated"]
    records = {r["patient_id"]: r for r in read_manifest(config.derived / "manifests/patients.json")}
    if cohort == "external":
        if not config.data.external_manifest:
            raise UnavailableError(
                "external_validation=UNAVAILABLE: supply eligible external PatientManifest with four volumes and curated diagnosis"
            )
        external = read_manifest(config.path(config.data.external_manifest))
        from pact_gbm.data.identifiers import canonical_id

        external_ids = {canonical_id(r["patient_id"]) for r in external}
        ids = [
            pid
            for pid in external_ids
            if pid in records
            and records[pid]["qc_status"] == "passed"
            and records[pid].get("label") in [0, 1]
        ]
        if not ids:
            raise UnavailableError("No QC-passed external MRI with verified labels")
        if set(ids) & set(
            info["split"]["fit_ids"]
            + info["split"]["validation_ids"]
            + info["split"]["test_ids"]
            + info["split"]["rna_fit_ids"]
        ):
            raise DataError("External cohort overlaps development")
    else:
        ids = info["split"]["test_ids"]
    features = load_features(
        records,
        ids,
        None if config.synthetic else config.model.weights_sha256,
        object_hash(config.as_dict()["preprocessing"]),
    )
    logits = predict(model, features, torch.device("cpu"), config.training.batch_size)
    labels = np.asarray([records[pid]["label"] for pid in ids])
    frame = prediction_frame(ids, labels, logits, info, info["checkpoint_hash"], cohort)
    with atomic_path(run / f"predictions_{cohort}.csv") as tmp:
        frame.to_csv(tmp, index=False)
    result = classification_metrics(labels, frame.probability.to_numpy())
    write_json(run / f"metrics_{cohort}.json", result)
    return result


def export_mri(run: Path) -> dict:
    model, info, config = load_trained(run)
    if info["method"] == "gene_only":
        raise DataError("Cannot export gene_only as an MRI classifier")
    deployment = MRIExport(model).eval()
    fixture = torch.randn(2, 16, config.model.feature_width, generator=torch.Generator().manual_seed(103))
    with torch.no_grad():
        original = model.predict_mri(features=fixture)["logits"]
        exported = deployment.predict_mri(features=fixture)["logits"]
    if not torch.allclose(original, exported, atol=1e-6, rtol=1e-6):
        raise DataError("Export equivalence failed")
    path = run / "mri_only.pt"
    save_torch(
        path,
        {
            "schema_version": 1,
            "model": deployment.state_dict(),
            "model_config": config.as_dict()["model"],
            "preprocessing_config": config.as_dict()["preprocessing"],
            "method": info["method"],
            "checkpoint_hash": info["checkpoint_hash"],
            "threshold": info.get("threshold", 0.5),
            "calibration": info["calibration"],
            "synthetic": info["synthetic"],
        },
    )
    result = {
        "path": str(path),
        "sha256": file_hash(path),
        "max_logit_difference": float((original - exported).abs().max()),
        "excluded": ["gene_encoder", "target_bank", "class_means", "ridge", "auxiliary_head"],
    }
    write_json(run / "export.json", result)
    return result


def predict_export(checkpoint: Path, manifest: Path, output: Path) -> dict:
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**artifact["model_config"])
    deployment = MRIExport(PACTModel(config, None, artifact["method"], synthetic=True))
    deployment.load_state_dict(artifact["model"], strict=True)
    deployment.eval()
    records = read_manifest(manifest)
    rows = []
    for record in records:
        # Labels, RNA, and banks are never read in this path; ID is only an output join key.
        feature_path, prepared_path = record.get("feature_path"), record.get("prepared_path")
        with torch.no_grad():
            if feature_path:
                pid = record.get("patient_id")
                if not pid:
                    raise DataError(
                        "Cached-feature manifest requires an ID for integrity checks, never as a model input"
                    )
                meta = read_json(Path(feature_path).with_suffix(".json"))
                if meta["inputs"]["preprocessing"]["config_hash"] != object_hash(
                    artifact["preprocessing_config"]
                ):
                    raise DataError("Feature preprocessing does not match exported model")
                features = load_features(
                    {pid: record}, [pid], None if artifact["synthetic"] else config.weights_sha256
                )
                result = deployment.predict_mri(features=torch.from_numpy(features))
            elif prepared_path:
                meta = read_json(Path(prepared_path).with_suffix(".json"))
                if meta["config_hash"] != object_hash(artifact["preprocessing_config"]):
                    raise DataError("Prepared MRI preprocessing does not match exported model")
                with np.load(prepared_path) as obj:
                    result = deployment.predict_mri(
                        images=torch.tensor(obj["images"].astype(np.float32))[None]
                    )
            else:
                raise DataError(
                    "predict-mri requires a prepared_path or feature_path; run MRI preprocessing first"
                )
        rows.append(
            {
                "patient_id": record.get("patient_id"),
                "logits": result["logits"][0].tolist(),
                "probabilities": result["probabilities"][0].tolist(),
            }
        )
    report = {
        "checkpoint_sha256": file_hash(checkpoint),
        "predictions": rows,
        "inference_modality": "MRI_only",
        "synthetic": artifact["synthetic"],
    }
    write_json(output, report)
    return report
