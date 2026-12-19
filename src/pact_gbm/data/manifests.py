from pathlib import Path

from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import object_hash
from pact_gbm.utils.io import read_json, write_json
from pact_gbm.utils.reproducibility import artifact_provenance


def write_manifest(path: Path, records: list[dict], provenance: dict) -> None:
    ids = [r["patient_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise DataError("Patient manifest contains duplicate canonical IDs")
    write_json(path, {"schema_version": 1, "records": records, "provenance": {**artifact_provenance(), **provenance},
                      "records_hash": object_hash(records)})


def read_manifest(path: Path) -> list[dict]:
    obj = read_json(path)
    if isinstance(obj, list):
        raise DataError("Manifest must include schema_version, records, and records_hash")
    if object_hash(obj["records"]) != obj["records_hash"]:
        raise DataError(f"Manifest hash mismatch: {path}")
    return obj["records"]
