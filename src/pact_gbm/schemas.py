from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PatientManifest:
    patient_id: str
    cohort: str = "TCGA"
    exam_id: str | None = None
    original_ids: list[str] = field(default_factory=list)
    sequences: dict[str, str] = field(default_factory=dict)
    segmentation_path: str | None = None
    rna_sample_id: str | None = None
    label: int | None = None
    subtype: str | None = None
    label_source: str = ""
    label_status: str = "unknown"
    diagnosis_text: str = ""
    diagnosis_version: str = ""
    age: float | None = None
    eligibility_status: str = "pending"
    qc_status: str = "not_run"
    exclusion_reason: list[str] = field(default_factory=list)
    source_hashes: dict[str, str] = field(default_factory=dict)
    is_external: bool = False
    prepared_path: str | None = None
    feature_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update({f"{k}_path": self.sequences.get(k) for k in ["t1", "t1ce", "t2", "flair"]})
        return out
