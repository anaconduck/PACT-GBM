import time
from pathlib import Path

import numpy as np

from pact_gbm.config import Config
from pact_gbm.data.archive_utils import extract
from pact_gbm.data.manifests import read_manifest, write_manifest
from pact_gbm.data.mri_preprocessing import preprocess
from pact_gbm.data.pathway_scoring import mean_expression_scores, read_gmt
from pact_gbm.data.rna_preprocessing import read_expression
from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import read_json, save_npz, write_json
from pact_gbm.utils.reproducibility import artifact_provenance


def prepare(config: Config, limit: int | None = None, dry_run: bool = False) -> dict:
    manifest_path = config.derived / "manifests/patients.json"
    if not manifest_path.exists():
        raise DataError("Run audit before prepare")
    records = read_manifest(manifest_path)
    sources = read_json(config.derived / "manifests/resolved_sources.json")
    eligible = [r for r in records if r["eligibility_status"] == "eligible_pending_qc"]
    candidates = [r for r in eligible if len(r["sequences"]) == 4]
    if limit is not None:
        if limit < 1:
            raise DataError("prepare --limit must be positive")
        # Interleave classes for bounded verification; never select by model output.
        by_class = {y: [r for r in candidates if r["label"] == y] for y in [0, 1]}
        candidates = [r for pair in zip_longest_records(by_class[0], by_class[1]) for r in pair if r][:limit]
    if dry_run:
        return {
            "dry_run": True,
            "mri_patients": len(candidates),
            "rna_patients": sum(bool(r["rna_sample_id"]) for r in eligible),
            "prepared_tensor_bytes": len(candidates) * 16 * 4 * 224 * 224 * 4,
            "patient_ids": [r["patient_id"] for r in candidates],
            "no_files_written": True,
        }
    started = time.perf_counter()
    completed, failed = [], []
    for rec in candidates:
        paths = {}
        for seq, ref in rec["sequences"].items():
            if "::" in ref:
                archive, member = ref.split("::", 1)
                paths[seq] = extract(
                    Path(archive),
                    config.derived / "extracted",
                    rec["source_hashes"][seq],
                    {member},
                    config.data.max_archive_bytes,
                    config.data.max_compression_ratio,
                )[member]
            else:
                paths[seq] = Path(ref)
        target = config.derived / "mri" / (rec["patient_id"] + ".npz")
        expected = {k: file_hash(v) for k, v in paths.items()}
        cached = read_json(target.with_suffix(".json")) if target.with_suffix(".json").exists() else {}
        try:
            if not (
                target.is_file()
                and cached.get("tensor_hash") == file_hash(target)
                and cached.get("source_hashes") == expected
                and cached.get("config_hash") == object_hash(config.as_dict()["preprocessing"])
            ):
                preprocess(paths, config.preprocessing, target)
            rec["prepared_path"] = str(target)
            rec["qc_status"] = "passed"
            rec["volume_hashes"] = expected
            completed.append(rec["patient_id"])
        except DataError as error:
            rec["qc_status"] = "failed"
            rec["exclusion_reason"].append(str(error))
            failed.append({"patient_id": rec["patient_id"], "reason": str(error)})
        write_manifest(
            manifest_path, records, {"stage": "prepare", "config_hash": object_hash(config.as_dict())}
        )
    if not sources.get("expression") or not sources.get("hallmark"):
        raise DataError("RNA preparation requires expression and Hallmark GMT; inspect audit blockers")
    expression, rna_meta = read_expression(
        Path(sources["expression"]),
        config.data.expression_kind,
        config.data.expression_confirmed,
        Path(sources["annotation"]) if sources.get("annotation") else None,
        Path(sources["uuid_mapping"]) if sources.get("uuid_mapping") else None,
    )
    rna = [r for r in eligible if r["rna_sample_id"] in expression.columns and not r["is_external"]]
    gene_sets = read_gmt(Path(sources["hallmark"]))
    scores, masks, coverage = mean_expression_scores(
        expression[[r["rna_sample_id"] for r in rna]].to_numpy().T,
        list(expression.index),
        gene_sets,
        config.data.min_genes,
        config.data.min_coverage,
    )
    if not masks.any():
        raise DataError(
            "No usable Hallmark pathway; check local gene mapping, assay coverage, and GMT provenance"
        )
    save_npz(
        config.derived / "expression/pathways.npz",
        scores=scores,
        mask=masks,
        ids=np.asarray([r["patient_id"] for r in rna]),
        labels=np.asarray([r["label"] for r in rna]),
        names=np.asarray(sorted(gene_sets)),
    )
    rna_meta.update(
        {
            **artifact_provenance(),
            "preprocessing_version": 2,
            "score": "mean_expression",
            "coverage": coverage,
            "panel": list(expression.index),
            "ids": [r["patient_id"] for r in rna],
            "pathways_hash": file_hash(config.derived / "expression/pathways.npz"),
            "expression_hash": file_hash(Path(sources["expression"])),
            "gmt_hash": file_hash(Path(sources["hallmark"])),
            "config_hash": object_hash(config.as_dict()["data"]),
            "learned_transforms": False,
        }
    )
    write_json(config.derived / "expression/pathways.json", rna_meta)
    result = {
        "prepared": completed,
        "failed": failed,
        "rna_patients": len(rna),
        "seconds": time.perf_counter() - started,
        "qc_total_passed": sum(r["qc_status"] == "passed" for r in records),
        "qc_total_not_run": sum(bool(r["sequences"]) and r["qc_status"] == "not_run" for r in records),
        "synthetic": config.synthetic,
    }
    write_json(config.path(config.output) / "audits/prepare.json", result)
    return result


def zip_longest_records(a: list, b: list):
    from itertools import zip_longest

    return zip_longest(a, b)
