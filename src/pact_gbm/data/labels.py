import csv
from pathlib import Path

from pact_gbm.data.identifiers import canonical_id
from pact_gbm.exceptions import DataError

LABELS = {"gbm": 1, "astro": 0, "oligo": 0}


def read_labels(path: Path, confirmed: bool, source: str) -> dict[str, dict]:
    if not confirmed or not source:
        raise DataError("Curated WHO2021 diagnosis provenance must be confirmed; historic project labels are insufficient")
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"case_id", "label"} <= set(reader.fieldnames or []):
            raise DataError("Curated labels require case_id,label columns")
        for row in reader:
            pid = canonical_id(row["case_id"])
            subtype = row["label"].strip().lower()
            if subtype not in LABELS:
                raise DataError(f"Unsupported integrated diagnosis {subtype!r} for {pid}")
            record = {"label": LABELS[subtype], "subtype": subtype}
            if pid in out and out[pid] != record:
                raise DataError(f"Conflicting diagnosis for {pid}")
            out[pid] = record
    return out
