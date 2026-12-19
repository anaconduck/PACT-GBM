from pathlib import Path

from pact_gbm.data.identifiers import canonical_id
from pact_gbm.data.manifests import read_manifest
from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash


def external_records(path: Path, min_age: int = 18) -> list[dict]:
    """Accept a provenance-bearing, exam-selected external manifest without guessing diagnosis."""
    records = read_manifest(path)
    seen = set()
    result = []
    for original in records:
        record = dict(original)
        pid = canonical_id(record["patient_id"])
        if pid in seen:
            raise DataError(f"External duplicate patient/exam after canonicalization: {pid}; select baseline explicitly")
        seen.add(pid)
        if not pid.startswith("UCSF-PDGM-"):
            raise DataError("External manifest currently supports explicitly identified UCSF-PDGM patients")
        if record.get("label") not in [0, 1] or not record.get("label_source") or record.get("label_status") not in {"curated", "curated_user_confirmed", "integrated_diagnosis"}:
            raise DataError(f"External diagnosis needs verified WHO2021 provenance: {pid}")
        if record.get("diagnosis_version") != "WHO2021" or record.get("subtype") not in {"gbm", "astro", "oligo"}:
            raise DataError(f"External IDH status alone is insufficient; provide integrated subtype and WHO2021 version: {pid}")
        if record["label"] != int(record["subtype"] == "gbm"):
            raise DataError(f"External label/subtype conflict: {pid}")
        if record.get("age") is None or record["age"] < min_age or not record.get("pretreatment_verified"):
            raise DataError(f"External adult/pretherapy eligibility unverified: {pid}")
        if not record.get("exam_id"):
            raise DataError(f"External baseline exam selection required: {pid}")
        seqs = record.get("sequences", {})
        if set(seqs) != {"t1", "t1ce", "t2", "flair"}:
            raise DataError(f"Four full structural volumes required: {pid}")
        resolved = {seq: (Path(value) if Path(value).is_absolute() else path.parent / value).resolve() for seq, value in seqs.items()}
        if any(not p.is_file() for p in resolved.values()):
            raise DataError(f"External full MRI volumes missing: {pid}")
        record.update(patient_id=pid, is_external=True, cohort="UCSF-PDGM", rna_sample_id=None,
                      sequences={k: str(p) for k, p in resolved.items()}, source_hashes={k: file_hash(p) for k, p in resolved.items()},
                      eligibility_status="eligible_pending_qc", qc_status="not_run", exclusion_reason=[])
        result.append(record)
    return result
