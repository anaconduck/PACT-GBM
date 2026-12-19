import time

import numpy as np
import torch

from pact_gbm.config import Config
from pact_gbm.data.manifests import read_manifest, write_manifest
from pact_gbm.exceptions import DataError
from pact_gbm.models.mri_encoder import MRIEncoder
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import read_json, save_npz, write_json
from pact_gbm.utils.reproducibility import artifact_provenance


def choose_device(config: Config) -> torch.device:
    name = config.model.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise DataError("CUDA requested but unavailable")
    return torch.device(name)


def extract_features(config: Config, limit: int | None = None) -> dict:
    path = config.derived / "manifests/patients.json"
    records = read_manifest(path)
    candidates = [r for r in records if r["qc_status"] == "passed" and r.get("prepared_path")]
    if limit:
        candidates = candidates[:limit]
    if not candidates:
        raise DataError("No QC-passed prepared MRI; run prepare first")
    device = choose_device(config)
    model = MRIEncoder(config.model, config.path(config.model.weights), config.synthetic).to(device).eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for rec in candidates:
        from pathlib import Path
        prepared = Path(rec["prepared_path"])
        prep_meta = read_json(prepared.with_suffix(".json"))
        key = {"patient_id": rec["patient_id"], "prepared_hash": file_hash(prepared), "preprocessing": prep_meta,
               "weights_hash": config.model.weights_sha256 if not config.synthetic else "synthetic_random_seeded",
               "model_config": config.as_dict()["model"]}
        target = config.derived / "features" / (rec["patient_id"] + ".npz")
        cached = read_json(target.with_suffix(".json")) if target.with_suffix(".json").exists() else {}
        if not target.is_file() or cached.get("key") != object_hash(key) or cached.get("feature_hash") != file_hash(target):
            with np.load(prepared) as obj:
                image = torch.from_numpy(obj["images"].astype(np.float32)).unsqueeze(0)
            features = model.encode_images(image).numpy()[0]
            stored = features.astype(config.model.cache_dtype)
            if not np.allclose(features, stored.astype(np.float32), atol=0.01, rtol=0.001):
                raise DataError("Feature storage precision exceeds tolerance")
            save_npz(target, features=stored)
            write_json(target.with_suffix(".json"), {**artifact_provenance(), "key": object_hash(key), "inputs": key,
                                                     "feature_hash": file_hash(target), "shape": list(stored.shape)})
        rec["feature_path"] = str(target)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    write_manifest(path, records, {"stage": "extract-features", "config_hash": object_hash(config.as_dict())})
    report = {"patients": len(candidates), "seconds": elapsed, "device": str(device),
              "dtype": "bf16" if device.type == "cuda" else "float32", "synthetic": config.synthetic,
              "max_memory_allocated": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
              "max_memory_reserved": torch.cuda.max_memory_reserved() if device.type == "cuda" else None}
    write_json(config.path(config.output) / "audits/feature_extraction.json", report)
    return report
