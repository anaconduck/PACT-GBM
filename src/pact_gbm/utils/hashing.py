import hashlib
import json
from pathlib import Path
from typing import Any

from pact_gbm.utils.io import clean_json


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(clean_json(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ids_hash(ids: list[str]) -> str:
    return object_hash(sorted(ids))


def array_hash(array) -> str:
    import numpy as np
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode())
    digest.update(str(values.shape).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def implementation_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for source in sorted(root.rglob("*.py")):
        digest.update(str(source.relative_to(root)).encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()
