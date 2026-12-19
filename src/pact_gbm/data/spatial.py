"""Explicit sidecar cache for the MRI-only spatial descriptors."""

from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

from pact_gbm.data.manifests import read_manifest
from pact_gbm.data.multiscale import cache_dir, inputs, read_one
from pact_gbm.exceptions import DataError
from pact_gbm.models.spatial import LOCAL_WIDTH, eligible, local_descriptors
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import read_json, save_npz, write_json


def spatial_dir(cfg):
    return cfg.path("outputs/smoke/spatial" if cfg.synthetic else "artifacts/internal_spatial/features")


def descriptor_key(base):
    return dict(
        schema=1,
        patient_id=base["patient_id"],
        prepared_hash=base["prepared_hash"],
        torch_version=base["torch_version"],
        precision="cpu_float32",
        extractor=file_hash(Path(__file__).parents[1] / "models/spatial.py"),
        width=LOCAL_WIDTH + 1,
    )


def read_spatial(path, expected):
    try:
        meta = read_json(path.with_suffix(".json"))
        if meta["inputs"] != expected or meta["sha256"] != file_hash(path):
            raise DataError("Stale spatial features. Run python run.py cache-spatial")
        with np.load(path, allow_pickle=False) as data:
            features = data["features"]
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as exc:
        raise DataError("Missing or corrupt spatial features. Run python run.py cache-spatial") from exc
    if (
        features.shape != (16, LOCAL_WIDTH + 1)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
    ):
        raise DataError("Invalid spatial feature matrix")
    eligible(torch.from_numpy(features[None, :, -1]))
    return features


def load_spatial(cfg, records, ids):
    result = {}
    for pid in ids:
        base = inputs(cfg, pid, records[pid])
        local = read_spatial(spatial_dir(cfg) / f"{pid}.npz", descriptor_key(base))
        global_features = read_one(cache_dir(cfg) / f"{pid}.npz", base)
        result[pid] = np.concatenate([global_features, local], axis=1)
    return result


def extract_spatial(cfg, plan):
    if not cfg.experiments.spatial_features:
        raise DataError("Expected the spatial profile")
    if not cfg.synthetic:
        weights = cfg.path(cfg.model.weights)
        if not weights.is_file() or file_hash(weights) != cfg.model.weights_sha256:
            raise DataError("Verified local ResNet18 checkpoint required")
    records = {r["patient_id"]: r for r in read_manifest(cfg.derived / "manifests/patients.json")}
    created = 0
    for i, pid in enumerate(plan["ids"], 1):
        record = records[pid]
        base = inputs(cfg, pid, record)
        global_path = cache_dir(cfg) / f"{pid}.npz"
        if not global_path.is_file() or not global_path.with_suffix(".json").is_file():
            raise DataError("Missing base features. Run python run.py cache-multiscale first")
        read_one(global_path, base)
        expected = descriptor_key(base)
        path = spatial_dir(cfg) / f"{pid}.npz"
        try:
            read_spatial(path, expected)
            continue
        except DataError:
            pass
        with np.load(record["prepared_path"], allow_pickle=False) as data:
            images = torch.from_numpy(data["images"].astype(np.float32))
        if images.shape != (16, 4, 224, 224):
            raise DataError("Unexpected prepared MRI dimensions")
        with torch.no_grad():
            features = local_descriptors(images)
            valid = eligible(features[None, :, -1])
        save_npz(path, features=features.numpy())
        write_json(
            path.with_suffix(".json"),
            dict(inputs=expected, sha256=file_hash(path), usable_slices=int(valid.sum())),
        )
        read_spatial(path, expected)
        created += 1
        print(f"Spatial MRI {i}/{len(plan['ids'])}", flush=True)
    return dict(patients=len(plan["ids"]), created=created, cache=str(spatial_dir(cfg)))
