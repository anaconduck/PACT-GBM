import importlib.metadata
import platform
import random
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def environment_report() -> dict[str, Any]:
    packages = {}
    for name in ["torch", "torchvision", "numpy", "scipy", "pandas", "scikit-learn", "nibabel",
                 "PyYAML", "matplotlib", "seaborn", "pytest", "ruff"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = None
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        gpu = {"name": prop.name, "bytes": prop.total_memory,
               "capability": list(torch.cuda.get_device_capability(0)),
               "bf16": torch.cuda.is_bf16_supported(), "arches": torch.cuda.get_arch_list()}
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
            "torch_cuda": torch.version.cuda, "gpu": gpu}


def artifact_provenance() -> dict[str, Any]:
    versions = {}
    for name in ["numpy", "scipy", "nibabel", "torch", "torchvision", "pact-gbm"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "software_versions": versions}
