import time
from contextlib import contextmanager

import torch


@contextmanager
def measured(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    result = {}
    started = time.perf_counter()
    yield result
    if device.type == "cuda":
        torch.cuda.synchronize()
    result.update(seconds=time.perf_counter()-started, device=str(device),
                  max_memory_allocated=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                  max_memory_reserved=torch.cuda.max_memory_reserved() if device.type == "cuda" else None)


def parameter_counts(model: torch.nn.Module) -> dict:
    return {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad)}


def benchmark(config, limit: int = 2) -> dict:
    from pathlib import Path
    import numpy as np
    from pact_gbm.data.feature_cache import choose_device
    from pact_gbm.data.manifests import read_manifest
    from pact_gbm.exceptions import DataError
    from pact_gbm.models.registry import build_model
    from pact_gbm.utils.io import write_json
    if limit < 1:
        raise DataError("Benchmark limit must be positive")
    records = [r for r in read_manifest(config.derived / "manifests/patients.json")
               if r["qc_status"] == "passed" and r.get("prepared_path")][:limit]
    if not records:
        raise DataError("Benchmark requires QC-passed prepared MRI")
    device = choose_device(config)
    model = build_model(config, "adapted_mm_moe").to(device).eval()
    features = []
    with measured(device) as extraction:
        for record in records:
            with np.load(Path(record["prepared_path"])) as obj:
                image = torch.tensor(obj["images"].astype(np.float32))[None]
            features.append(model.mri.encode_images(image))
    cache = torch.cat(features).to(device)
    with measured(device) as head:
        with torch.no_grad():
            for _ in range(10):
                model.predict_mri(features=cache)
    result = {"patients": len(records), "patient_ids": [r["patient_id"] for r in records],
              "frozen_extraction_uncached": extraction, "cached_head_ten_forwards": head,
              "parameters": parameter_counts(model), "synthetic": config.synthetic,
              "trained_head": False, "training_performed": False,
              "interpretation": "Runtime of verified backbone and initialized head only; no clinical prediction results"}
    write_json(config.path(config.output) / "audits/benchmark.json", result)
    return result
