"""Isolated, label-free, per-patient descriptors for internal development."""

from pathlib import Path

import numpy as np
import torch

from pact_gbm.data.feature_cache import choose_device
from pact_gbm.data.manifests import read_manifest
from pact_gbm.exceptions import DataError
from pact_gbm.models.mri_encoder import MRIEncoder
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import read_json, save_npz, write_json


def cache_dir(cfg):
    return cfg.path("outputs/smoke/multiscale" if cfg.synthetic else "artifacts/internal_multiscale/features")


def inputs(cfg, pid, record):
    if record["is_external"] or record["qc_status"] != "passed" or record["patient_id"] != pid:
        raise DataError("Only QC-passed internal MRI is eligible")
    if not record.get("prepared_path") or Path(pid).name != pid:
        raise DataError("Missing prepared image or invalid canonical ID")
    prepared = Path(record["prepared_path"])
    meta = read_json(prepared.with_suffix(".json"))
    digest = file_hash(prepared)
    if (
        digest != meta["tensor_hash"]
        or meta["config_hash"] != object_hash(cfg.as_dict()["preprocessing"])
        or meta["qc_status"] != "passed"
        or meta.get("segmentation_used_for_input") is not False
        or record["volume_hashes"] != meta["source_hashes"]
        or meta["sequence_order"] != ["t1", "t1ce", "t2", "flair"]
    ):
        raise DataError("Stale MRI tensors or sequence order. Check the v2 preparation.")
    return dict(
        patient_id=pid,
        prepared_hash=digest,
        weights=cfg.model.weights_sha256,
        encoder=file_hash(Path(__file__).parents[1] / "models/mri_encoder.py"),
        feature_set="multiscale_contrast",
        width=928,
        schema=1,
        precision="bf16" if choose_device(cfg).type == "cuda" else "float32",
        torch_version=str(torch.__version__),
    )


def read_one(path, expected):
    meta = read_json(path.with_suffix(".json"))
    if meta["inputs"] != expected or meta["sha256"] != file_hash(path):
        raise DataError("Changed multiscale cache. Run python run.py cache-multiscale")
    with np.load(path, allow_pickle=False) as z:
        features = z["features"]
    if features.shape != (16, 928) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise DataError("Invalid multiscale tensor")
    return features


def load_multiscale(cfg, records, ids):
    values = {}
    for pid in ids:
        path = cache_dir(cfg) / f"{pid}.npz"
        if not path.exists() or not path.with_suffix(".json").exists():
            raise DataError("Missing multiscale features. Run python run.py cache-multiscale")
        values[pid] = read_one(path, inputs(cfg, pid, records[pid]))
    return values


def extract_multiscale(cfg, plan):
    if not cfg.experiments.compare_mri_features or cfg.model.feature_set != "multiscale_contrast":
        raise DataError("Use configs/internal_multiscale.yaml")
    records = {r["patient_id"]: r for r in read_manifest(cfg.derived / "manifests/patients.json")}
    device = choose_device(cfg)
    encoder = MRIEncoder(cfg.model, cfg.path(cfg.model.weights), cfg.synthetic).to(device).eval()
    created = 0
    for i, pid in enumerate(plan["ids"], 1):
        record = records[pid]
        expected = inputs(cfg, pid, record)
        path = cache_dir(cfg) / f"{pid}.npz"
        if path.is_file() and path.with_suffix(".json").is_file():
            try:
                read_one(path, expected)
                continue
            except (DataError, ValueError, KeyError):
                pass
        with np.load(record["prepared_path"], allow_pickle=False) as z:
            images = torch.from_numpy(z["images"].astype(np.float32)).unsqueeze(0)
        features = encoder.encode_images(images)[0].numpy()
        if not np.isfinite(features).all():
            raise DataError("Nonfinite MRI descriptors")
        save_npz(path, features=features)
        write_json(
            path.with_suffix(".json"),
            dict(
                inputs=expected,
                sha256=file_hash(path),
                device=str(device),
                precision="bf16" if device.type == "cuda" else "float32",
            ),
        )
        created += 1
        print(f"MRI descriptors {i}/{len(plan['ids'])}", flush=True)
    return dict(patients=len(plan["ids"]), created=created, cache=str(cache_dir(cfg)))
