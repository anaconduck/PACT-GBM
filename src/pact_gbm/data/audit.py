import csv
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pact_gbm.config import Config
from pact_gbm.data.identifiers import canonical_id, sample_type, sequence_name
from pact_gbm.data.inventory import inventory, resolve_role
from pact_gbm.data.labels import read_labels
from pact_gbm.data.manifests import read_manifest, write_manifest
from pact_gbm.exceptions import DataError
from pact_gbm.schemas import PatientManifest
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import atomic_path, read_json, write_json

EXIT_CODES = {"READY": 0, "RAW_PROCESSABLE": 10, "NEEDS_FILES": 20, "INCOMPATIBLE": 30}


def audit(config: Config) -> dict:
    root = config.path(config.data.root)
    if not root.is_dir():
        raise DataError(f"Dataset root not found: {root}")
    rows = inventory(root, config.derived / "manifests/hash_cache.json",
                     config.data.max_archive_bytes, config.data.max_compression_ratio)
    resolved = {}
    for role in ["labels", "clinical", "expression", "hallmark", "annotation", "uuid_mapping"]:
        override = getattr(config.data, role)
        path = resolve_role(rows, role, config.path(override) if override else None)
        resolved[role] = str(path) if path else None
    reasons = []
    labels = {}
    if resolved["labels"]:
        try:
            labels = read_labels(Path(resolved["labels"]), config.data.labels_confirmed, config.data.label_source)
        except DataError as error:
            reasons.append(str(error))
    else:
        reasons.append("Missing curated WHO2021 case_id,label table")
    clinical = {}
    if resolved["clinical"]:
        with Path(resolved["clinical"]).open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                clinical[r["sampleID"]] = r
    patients = {}
    exams = defaultdict(lambda: defaultdict(dict))
    for source in rows:
        candidates = source.get("members", []) if source["role"] == "archive" else (
            [{"name": source["path"]}] if source["role"] == "mri_volume" else [])
        for member in candidates:
            seq = sequence_name(member["name"], config.data.sequence_aliases)
            if not seq:
                continue
            match = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}|UCSF-PDGM-\d+", member["name"], re.I)
            if not match:
                reasons.append(f"MRI requires official patient mapping: {member['name']}")
                continue
            pid = canonical_id(match[0])
            date = re.search(r"\d{4}\.\d{2}\.\d{2}", member["name"])
            exam = date[0] if date else "baseline_unspecified"
            ref = source["path"] + "::" + member["name"] if source["role"] == "archive" else source["path"]
            if seq in exams[pid][exam]:
                raise DataError(f"Ambiguous duplicate sequence {pid}/{exam}/{seq}")
            exams[pid][exam][seq] = (ref, source["sha256"])
    for pid, available in sorted(exams.items()):
        # These source archives contain preoperative exams; chronology is never inferred from outcomes.
        exam = sorted(available)[0]
        rec = PatientManifest(patient_id=pid, exam_id=exam, original_ids=[pid])
        rec.is_external = pid.startswith("UCSF-")
        rec.cohort = "UCSF-PDGM" if rec.is_external else "TCGA"
        for seq, (ref, digest) in available[exam].items():
            rec.sequences[seq] = ref
            rec.source_hashes[seq] = digest
        if len(available) > 1:
            rec.exclusion_reason.append("earliest_preoperative_exam_selected")
        patients[pid] = rec
    rna_samples = []
    if resolved["expression"]:
        from pact_gbm.data.rna_preprocessing import expression_sample_ids
        try:
            rna_samples = expression_sample_ids(Path(resolved["expression"]), Path(resolved["uuid_mapping"]) if resolved.get("uuid_mapping") else None)
        except DataError as error:
            reasons.append(str(error))
        for sid in sorted(rna_samples):
            try:
                pid = canonical_id(sid)
            except DataError:
                reasons.append("RNA header requires local identifier mapping or orientation override")
                continue
            if sample_type(sid) != "01":
                continue
            rec = patients.setdefault(pid, PatientManifest(patient_id=pid, original_ids=[pid]))
            if rec.rna_sample_id is None:
                rec.rna_sample_id = sid
                rec.original_ids.append(sid)
    for pid, rec in patients.items():
        if pid in labels:
            rec.label = labels[pid]["label"]
            rec.subtype = labels[pid]["subtype"]
            rec.diagnosis_text = rec.subtype
            rec.label_source = config.data.label_source
            rec.diagnosis_version = config.data.label_version
            rec.label_status = "curated_user_confirmed"
        else:
            rec.exclusion_reason.append("missing_curated_diagnosis")
        c = clinical.get(rec.rna_sample_id or pid + "-01", {})
        age = c.get("age_at_initial_pathologic_diagnosis", "")
        if age:
            rec.age = float(age)
        if rec.age is None:
            rec.exclusion_reason.append("adult_eligibility_unknown")
        elif rec.age < config.data.min_age:
            rec.exclusion_reason.append("age_below_minimum")
        if c.get("history_of_neoadjuvant_treatment", "").lower() != "no":
            rec.exclusion_reason.append("pretreatment_status_unverified")
        if rec.sequences and set(rec.sequences) != {"t1", "t1ce", "t2", "flair"}:
            rec.exclusion_reason.append("missing_sequence")
        exclusion = [x for x in rec.exclusion_reason if x != "earliest_preoperative_exam_selected"]
        rec.eligibility_status = "eligible_pending_qc" if not exclusion else "excluded"
    records = [rec.as_dict() for _, rec in sorted(patients.items())]
    if config.data.external_manifest:
        from pact_gbm.data.external import external_records
        ext = external_records(config.path(config.data.external_manifest), config.data.min_age)
        if {r["patient_id"] for r in ext} & {r["patient_id"] for r in records}:
            raise DataError("External manifest overlaps discovered patients; configure one source per external patient")
        records.extend(ext)
    previous_path = config.derived / "manifests/patients.json"
    if previous_path.exists():
        previous = {r["patient_id"]: r for r in read_manifest(previous_path)}
        for rec in records:
            old = previous.get(rec["patient_id"], {})
            if old.get("source_hashes") == rec["source_hashes"] and old.get("label") == rec["label"]:
                for field in ["prepared_path", "feature_path", "qc_status", "volume_hashes"]:
                    if field in old:
                        rec[field] = old[field]
                prep = Path(rec["prepared_path"]) if rec.get("prepared_path") else None
                if prep and (not prep.is_file() or not prep.with_suffix(".json").exists() or
                             read_json(prep.with_suffix(".json")).get("config_hash") != object_hash(config.as_dict()["preprocessing"])):
                    rec.update(prepared_path=None, feature_path=None, qc_status="not_run")
    eligible = [r for r in records if r["eligibility_status"] == "eligible_pending_qc" and not r["is_external"]]
    mri = [r for r in eligible if len(r["sequences"]) == 4]
    rna = [r for r in eligible if r["rna_sample_id"]]
    pairs = [r for r in mri if r["rna_sample_id"]]
    def classes(rs):
        return dict(Counter(str(r["label"]) for r in rs))
    ready_data = len({r["label"] for r in mri}) == 2
    if not resolved["expression"]:
        reasons.append("Missing RNA expression matrix with resolvable patient IDs")
    if not config.data.expression_confirmed:
        reasons.append("Expression units/transform require explicit confirmation")
    if not resolved["hallmark"]:
        reasons.append("Missing local human Hallmark GMT with 50 symbol gene sets")
    weights = config.path(config.model.weights)
    weights_ok = weights.is_file() and file_hash(weights) == config.model.weights_sha256
    status = "RAW_PROCESSABLE" if ready_data and not reasons else "NEEDS_FILES"
    if not exams or (mri and len({r['label'] for r in mri}) < 2):
        status = "INCOMPATIBLE"
    prepared_ready = ready_data and all(r["qc_status"] == "passed" for r in mri)
    features_ready = prepared_ready and all(r.get("feature_path") and Path(r["feature_path"]).is_file() for r in mri)
    rna_ready = (config.derived / "expression/pathways.npz").exists() and (config.derived / "expression/pathways.json").exists()
    if rna_ready:
        expr_meta = read_json(config.derived / "expression/pathways.json")
        rna_ready = expr_meta.get("config_hash") == object_hash(config.as_dict()["data"])
        if resolved["expression"] and resolved["hallmark"]:
            rna_ready = rna_ready and expr_meta.get("expression_hash") == file_hash(Path(resolved["expression"])) and expr_meta.get("gmt_hash") == file_hash(Path(resolved["hallmark"]))
    if features_ready and rna_ready and weights_ok and not reasons:
        status = "READY"
    report = {"status": status, "exit_code": EXIT_CODES[status], "timestamp": datetime.now(timezone.utc).isoformat(),
              "synthetic": config.synthetic, "resolved_sources": resolved, "inventory": rows,
              "blockers": sorted(set(reasons)), "label_distribution": dict(Counter(r["subtype"] for r in labels.values())),
              "flow": {"mri_discovered": len(exams), "identity_valid": len(exams),
                       "four_sequence": sum(len(r["sequences"]) == 4 for r in records),
                       "voxel_qc_passed": sum(r["qc_status"] == "passed" for r in records),
                       "voxel_qc_status": "eligible_complete" if prepared_ready else ("partial" if any(r["qc_status"] == "passed" for r in records) else "not_run"),
                       "label_eligible_mri": len(mri), "rna_eligible": len(rna), "true_pairs_before_qc": len(pairs),
                       "mri_classes": classes(mri), "rna_classes": classes(rna), "pair_classes": classes(pairs),
                       "rna_samples": len(rna_samples), "sample_types": dict(Counter(sample_type(x) for x in rna_samples)),
                       "mri_only": len(mri)-len(pairs), "gene_only": len(rna)-len(pairs),
                       "external_patients": sum(r["is_external"] for r in records)},
              "readiness": {"audit_ready": "READY", "internal_mri_ready": "READY" if features_ready else ("RAW_PROCESSABLE" if ready_data else "NEEDS_FILES"),
                            "multimodal_ready": status, "pact_anchor_ready": "READY" if status == "READY" and pairs else ("RAW_PROCESSABLE" if pairs and not reasons else "NEEDS_FILES"),
                            "external_ready": "RAW_PROCESSABLE" if any(r["is_external"] for r in records) else "NEEDS_FILES", "pretrained_ready": "READY" if weights_ok else "NEEDS_FILES"},
              "external_validation": "AVAILABLE_PENDING_QC" if any(r["is_external"] for r in records) else "UNAVAILABLE",
              "notes": ["Local labels: user confirmed source; distribution differs from paper; no record-level remote comparison.",
                        "Header availability is not voxel/anatomical QC. No historic diagnosis substitution."]}
    provenance = {"config_hash": object_hash(config.as_dict()), "sources": resolved,
                  "source_hashes": {r["relative_path"]: r["sha256"] for r in rows}}
    write_manifest(config.derived / "manifests/patients.json", records, provenance)
    write_json(config.derived / "manifests/resolved_sources.json", resolved)
    write_json(config.path(config.output) / "audits/audit.json", report)
    write_json(config.path(config.output) / "audits/resolved_config.json", config.as_dict())
    md = "# Audit dataset aktual\n\nStatus: **" + status + "**\n\n"
    md += "\n".join(f"- {k}: {v}" for k, v in report["flow"].items())
    md += "\n\nQC voxel lengkap belum dijalankan. Label dikonfirmasi pengguna; distribusi CSV berbeda dari paper.\n"
    md += "\n".join("- " + x for x in report["blockers"])
    target = config.path(config.output) / "audits/DATA_AUDIT.md"
    with atomic_path(target) as temp:
        temp.write_text(md)
    return report
