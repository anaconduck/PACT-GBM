"""Streaming QC and patient-level evidence for the manuscript protocol."""

import gzip
import hashlib
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from pact_gbm.data.audit import audit
from pact_gbm.data.identifiers import canonical_id, sample_type, sequence_name
from pact_gbm.data.manifests import read_manifest
from pact_gbm.data.pathway_scoring import mean_expression_scores, read_gmt
from pact_gbm.data.rna_preprocessing import read_expression
from pact_gbm.exceptions import DataError
from pact_gbm.utils.io import atomic_path, write_json
from pact_gbm.utils.hashing import file_hash, object_hash


def csv(path, rows, columns=None):
    with atomic_path(path) as tmp:
        pd.DataFrame(rows, columns=columns).to_csv(tmp, index=False)


def inspect_volume(job):
    path, name, *known = job
    result = dict(path=str(path), member=name, status="PASS")
    try:
        match = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}|UCSF-PDGM-\d+", name, re.I)
        pid = known[0] if known else canonical_id(match[0])
        seq = known[1] if known else sequence_name(name) or "mask"
        result.update(patient_id=pid, sequence=seq)
        if path.name == name:
            data = path.read_bytes()
        else:
            with zipfile.ZipFile(path) as z:
                data = z.read(name)
        if data.startswith(b"version https://git-lfs") or not data:
            raise DataError("empty or LFS pointer")
        result["sha256"] = hashlib.sha256(data).hexdigest()
        im = nib.Nifti1Image.from_bytes(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
        v = np.asarray(im.dataobj)
        if v.ndim != 3 or not np.isfinite(im.affine).all() or abs(np.linalg.det(im.affine[:3, :3])) < 1e-8:
            raise DataError("invalid geometry")
        if not np.isfinite(v).all() or v.min() == v.max() or not np.count_nonzero(v):
            raise DataError("nonfinite, empty or constant")
        ras = nib.as_closest_canonical(im)
        result.update(
            shape=str(v.shape),
            orientation="".join(nib.aff2axcodes(im.affine)),
            spacing=str(tuple(map(float, im.header.get_zooms()))),
            grid=object_hash([ras.shape, ras.affine.round(5)]),
            foreground=int(np.count_nonzero(v)),
            voxel_hash=hashlib.sha256(np.asarray(ras.dataobj).tobytes()).hexdigest(),
        )
    except Exception as exc:
        result.update(status="BLOCKED", error=str(exc))
    return result


def inspect_all(cfg):
    out = cfg.path("reports/audit")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "gate.json", {"development": "BLOCKED", "reason": "audit incomplete"})
    a = audit(cfg)
    sources = a["resolved_sources"]
    records = read_manifest(cfg.derived / "manifests/patients.json")
    jobs = []
    for row in a["inventory"]:
        path = Path(row["path"])
        if row["role"] == "archive":
            jobs.extend(
                (path, m["name"]) for m in row["members"] if m["name"].lower().endswith((".nii.gz", ".nii"))
            )
        elif row["role"] == "mri_volume":
            jobs.append((path, path.name))
    for rec in records:
        if rec["is_external"]:
            jobs.extend(
                (Path(n), Path(n).name, rec["patient_id"], seq) for seq, n in rec["sequences"].items()
            )
    with ThreadPoolExecutor(4) as pool:
        volumes = list(pool.map(inspect_volume, jobs))
    csv(out / "mri_inventory.csv", volumes)
    groups = defaultdict(list)
    hashes = defaultdict(set)
    for v in volumes:
        groups[v.get("patient_id", "unknown")].append(v)
        for k in ["sha256", "voxel_hash"]:
            if k in v and v.get("sequence") != "mask":
                hashes[v[k]].add(v["patient_id"])
    dup = [(h, "|".join(sorted(p))) for h, p in hashes.items() if len(p) > 1]
    csv(out / "mri_duplicates.csv", dup, ["hash", "patients"])
    qc = []
    for pid, vs in groups.items():
        missing = {"t1", "t1ce", "t2", "flair"} - {v.get("sequence") for v in vs}
        issues = [v["error"] for v in vs if v["status"] != "PASS"]
        if len({v.get("grid") for v in vs}) != 1:
            issues.append("inconsistent canonical grid")
        qc.append(
            dict(
                patient_id=pid,
                missing="|".join(sorted(missing)),
                issues="|".join(issues),
                masks=sum(v.get("sequence") == "mask" for v in vs),
                status="BLOCKED" if issues or missing else "PASS",
            )
        )
    csv(out / "mri_qc_per_patient.csv", qc)
    csv(
        out / "mri_missing_modalities.csv",
        [q for q in qc if q["missing"]],
        list(qc[0]) if qc else ["patient_id"],
    )
    blockers = list(a["blockers"])
    internal_issues = [q for q in qc if q["status"] != "PASS" and not q["patient_id"].startswith("UCSF-")]
    external_issues = [q for q in qc if q["status"] != "PASS" and q["patient_id"].startswith("UCSF-")]
    if dup or internal_issues:
        blockers.append("Unresolved MRI QC/duplicates")
    if not a["flow"]["true_pairs_before_qc"] or len(a["flow"]["mri_classes"]) != 2:
        blockers.append("Insufficient paired data or classes")
    if any(not sources[k] for k in ["labels", "expression", "hallmark"]):
        raise DataError(str(blockers))
    expr, meta = read_expression(
        Path(sources["expression"]),
        cfg.data.expression_kind,
        cfg.data.expression_confirmed,
        Path(sources["annotation"]) if sources["annotation"] else None,
        Path(sources["uuid_mapping"]) if sources["uuid_mapping"] else None,
    )
    selection = []
    selected = {r["rna_sample_id"] for r in records if r["rna_sample_id"]}
    for sid in expr.columns:
        sel = sid in selected
        selection.append(
            dict(
                patient_id=canonical_id(sid),
                sample_id=sid,
                sample_type=sample_type(sid),
                selected=sel,
                reason="primary"
                if sel
                else ("secondary_aliquot" if sample_type(sid) == "01" else "not_primary"),
                finite=bool(np.isfinite(expr[sid]).all()),
                negative=int((expr[sid] < 0).sum()),
            )
        )
    for name in ["rna_sample_selection", "rna_id_mapping"]:
        csv(out / f"{name}.csv", selection)
    by_patient = (
        pd.DataFrame(selection)
        .groupby("patient_id")
        .agg(
            samples=("sample_id", "size"),
            selected=("selected", "sum"),
            finite=("finite", "all"),
            negative=("negative", "sum"),
        )
        .reset_index()
    )
    csv(out / "rna_qc_per_patient.csv", by_patient)
    external_dir = cfg.path("external_data")
    from pact_gbm.data.inventory import raw_files

    extfiles = (
        [
            p
            for p in raw_files(external_dir)
            if p not in {external_dir / "download.py", external_dir / "README.md"}
        ]
        if external_dir.is_dir()
        else []
    )
    csv(
        out / "external_inventory.csv",
        [
            dict(
                path=str(p),
                size=p.stat().st_size,
                sha256=file_hash(p),
                classification="REQUIRED_EXTERNAL"
                if p.name.endswith((".nii", ".nii.gz", ".csv"))
                else "NEEDS_VERIFICATION",
            )
            for p in extfiles
        ],
        ["path", "size", "sha256", "classification"],
    )
    meta.update(
        genes=len(expr),
        samples=len(selection),
        zero_variance=int((expr.std(axis=1) == 0).sum()),
        primary=len(selected),
        patients=len({r["patient_id"] for r in selection}),
        sample_types=Counter(r["sample_type"] for r in selection),
        source_hash=file_hash(Path(sources["expression"])),
        unit="log2(norm_count+1)"
        if cfg.data.expression_kind == "log_normalized_expression"
        else cfg.data.expression_kind,
    )
    write_json(out / "rna_inventory.json", meta)
    sets = read_gmt(Path(sources["hallmark"]))
    _, _, cover = mean_expression_scores(
        expr.to_numpy().T, list(expr.index), sets, cfg.data.min_genes, cfg.data.min_coverage
    )
    csv(out / "pathway_coverage.csv", cover)
    write_json(
        out / "gene_mapping_report.json",
        {
            k: {"mapped": sorted(s & set(expr.index)), "missing": sorted(s - set(expr.index))}
            for k, s in sets.items()
        },
    )
    if not any(c["valid"] for c in cover):
        blockers.append("No usable pathways")
    csv(out / "cohort_manifest.csv", records)
    csv(out / "exclusion_reasons.csv", [r for r in records if r["exclusion_reason"]])
    eligible = [r for r in records if r["eligibility_status"] == "eligible_pending_qc"]
    V = {r["patient_id"] for r in eligible if r["sequences"] and not r["is_external"]}
    G = {r["patient_id"] for r in eligible if r["rna_sample_id"] and not r["is_external"]}
    E = {r["patient_id"] for r in eligible if r["is_external"]}
    counts = []
    for name, ids, expected in [
        ("V", V, [61, 38, 12]),
        ("G", G, [42, 55, 21]),
        ("P", V & G, [24, 38, 12]),
        ("U", V - G, [37, 0, 0]),
        ("R", G - V, [18, 17, 9]),
        ("E", E, [368, 90, 13]),
    ]:
        n = Counter(r["subtype"] for r in eligible if r["patient_id"] in ids)
        classes = ["gbm", "astro", "oligo"]
        state = "PASS" if [n[k] for k in classes] == expected else "PASS_WITH_WARNINGS"
        if name == "E" and not E:
            state = "NEEDS_FILES"
        counts.append(
            dict(
                subset=name,
                **{k: n[k] for k in classes},
                total=len(ids),
                expected=sum(expected),
                expected_by_class=str(expected),
                status=state,
            )
        )
    csv(out / "cohort_comparison.csv", counts)
    write_json(
        out / "pairing_report.json",
        dict(
            counts=counts,
            raw_matches=sum(bool(r["sequences"] and r["rna_sample_id"]) for r in records),
            missingness_by_label=Counter(r["label"] for r in eligible if r["patient_id"] in V - G),
        ),
    )
    roles = {
        "labels": "REQUIRED_LABEL",
        "expression": "REQUIRED_MAIN",
        "archive": "REQUIRED_MAIN",
        "clinical": "REQUIRED_MAIN",
        "hallmark": "REQUIRED_MAIN",
        "mri_volume": "REQUIRED_MAIN",
    }
    csv(
        out / "sources.csv",
        [
            dict(
                path=r["relative_path"],
                sha256=r["sha256"],
                role=r["role"],
                classification="REDUNDANT" if r["duplicate_of"] else roles.get(r["role"], "OPTIONAL"),
            )
            for r in a["inventory"]
        ],
    )
    result = dict(
        development="BLOCKED" if blockers else "PASS_WITH_WARNINGS",
        external="PASS" if E else "NEEDS_FILES",
        warnings=[
            "Check class-dependent RNA availability",
            "Curated CSV class totals differ from published table",
        ],
        blockers=blockers,
        counts=counts,
        volumes=len(volumes),
        source_hashes={r["path"]: r["sha256"] for r in a["inventory"]},
        config=object_hash(cfg.as_dict()["data"]),
    )
    if external_issues:
        result["external"] = "BLOCKED"
    if E and not cfg.data.external_manifest:
        result["external"] = "NEEDS_FILES"
    result["source_stats"] = {
        name: [Path(name).stat().st_size, Path(name).stat().st_mtime_ns, Path(name).stat().st_ctime_ns]
        for name in result["source_hashes"]
    }
    result["label_distribution"] = a["label_distribution"]
    result["flow"] = a["flow"]
    write_json(out / "gate.json", result)
    return result
