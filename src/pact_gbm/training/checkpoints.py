import random
from pathlib import Path

import numpy as np
import torch

from pact_gbm.exceptions import DataError
from pact_gbm.utils.io import save_torch


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, metadata: dict) -> None:
    save_torch(path, {"schema_version": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "epoch": epoch, "rng": rng_state(), "metadata": metadata})


def load_checkpoint(path: Path, expected_key: str | None = None) -> dict:
    # Full training checkpoints contain optimizer and RNG state; only load locally produced trusted files.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if expected_key is not None and checkpoint["metadata"]["compatibility_key"] != expected_key:
        raise DataError("Resume rejected: config, data, split, target, or feature hashes changed")
    return checkpoint
