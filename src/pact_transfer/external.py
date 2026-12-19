"""UCSF-PDGM v5 baseline selection and evaluation of a completed internal protocol."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from pact_gbm.config import load_config
from pact_gbm.data.feature_cache import choose_device
from pact_gbm.data.identifiers import canonical_id
from pact_gbm.data.mri_preprocessing import preprocess
from pact_gbm.data.research_audit import csv
from pact_gbm.evaluation.manuscript import bootstrap, wilson
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.exceptions import DataError, PactError
from pact_gbm.models.mri_encoder import MRIEncoder
from pact_gbm.models.spatial import eligible, local_descriptors
from pact_gbm.paired_rank.features import patient
from pact_gbm.utils.hashing import file_hash, object_hash, implementation_hash
from pact_gbm.utils.io import read_json, write_json, save_npz
from .baselines import GUIDED, CLASSICAL, predict
from .context import context
from .publication import curves, comparisons
from .journal import external_table
from .substudies import MAIN
from .diagnostics import confusion_panel, image_sensitivity

REV = "e9372219cf1cd2fdd52260cd45f7514b4aa7638e"
SOURCE = "https://www.cancerimagingarchive.net/collection/ucsf-pdgm/"
DIAGNOSIS = "Final pathologic diagnosis (WHO 2021)"
LABELS = {
    "Glioblastoma, IDH-wildtype": "gbm",
    "Astrocytoma, IDH-mutant": "astro",
    "Astrocytoma, IDH-wildtype": "astro",
    "Oligodendroglioma, IDH-mutant, 1p/19q-codeleted": "oligo",
}
METHODS = ("pact", "primary_only", *CLASSICAL, *GUIDED)


def select(data, root, hashes):
    cases = []
    excluded = []
    seen = set()
    for row in data.to_dict("records"):
        exam = str(row["ID"]).strip()
        if re.fullmatch(r"UCSF-PDGM-\d+_FU\d+d", exam, re.I):
            excluded.append(dict(exam=exam, reason="follow_up"))
            continue
        if not re.fullmatch(r"UCSF-PDGM-\d+", exam):
            raise DataError("Unrecognized UCSF examination")
        pid = canonical_id(exam)
        if pid in seen:
            raise DataError("Duplicate canonical baseline")
        seen.add(pid)
        age = pd.to_numeric(row["Age at MRI"], errors="coerce")
        diagnosis = str(row[DIAGNOSIS]).strip()
        if not np.isfinite(age) or age < 18 or diagnosis not in LABELS:
            excluded.append(
                dict(exam=exam, reason="age" if not np.isfinite(age) or age < 18 else "diagnosis")
            )
            continue
        seq = {
            k: f"{pid}/{pid}_{suffix}.nii.gz"
            for k, suffix in zip(("t1", "t1ce", "t2", "flair"), ("T1", "T1c", "T2", "FLAIR"), strict=True)
        }
        for name in seq.values():
            if (
                name not in hashes
                or not (root / name).is_file()
                or not (root / name).resolve().is_relative_to(root.resolve())
            ):
                raise DataError("Missing or unverified baseline MRI. Run download.py --verify")
        cases.append(
            dict(
                patient_id=pid,
                exam=exam,
                age=float(age),
                diagnosis=diagnosis,
                subtype=LABELS[diagnosis],
                label=int(LABELS[diagnosis] == "gbm"),
                prior_biopsy=row["Biopsy prior to imaging"],
                sequences=seq,
            )
        )
    return cases, excluded


def audit(cfg):
    directory = cfg.path("external_data")
    root = directory / "UCSF-PDGM"
    verified = read_json(directory / ".cache/verified-1982.json")
    if verified["revision"] != REV or verified["repo"] != "MedOtter/UCSF-PDGM":
        raise DataError("Expected verified MedOtter v5 mirror")
    hashes = verified["sha256"]
    metadata = root / "UCSF-PDGM-metadata_v5.csv"
    if file_hash(metadata) != hashes[metadata.name]:
        raise DataError("Metadata checksum mismatch")
    data = pd.read_csv(metadata, encoding="latin1", keep_default_na=False)
    cases, excluded = select(data, root, hashes)
    if len(data) != 501 or len(cases) + sum(e["reason"] != "follow_up" for e in excluded) != 495:
        raise DataError("Unexpected UCSF baseline count")
    counts = dict(
        exams=len(data),
        excluded=Counter(e["reason"] for e in excluded),
        candidates=len(cases),
        subtypes=Counter(r["subtype"] for r in cases),
        prior_biopsy=Counter(r["prior_biopsy"] for r in cases),
        voxel_qc="not_run",
    )
    out = cfg.path("reports/ucsf")
    write_json(
        out / "audit.json", dict(source=SOURCE, revision=REV, metadata=hashes[metadata.name], **counts)
    )
    csv(out / "exclusions.csv", excluded)
    csv(out / "candidates.csv", cases)
    print(counts)
    return cases, hashes, root


def snapshot(cfg):
    runs = cfg.path("results/pact")
    if not (runs / "completed.json").is_file():
        raise DataError("Run python run.py evaluate-all to completion first")
    completed = read_json(runs / "completed.json")
    if not re.fullmatch("[0-9a-f]{16}", completed["run"]):
        raise DataError("Invalid internal run ID")
    base = runs / completed["run"]
    manifest = read_json(base / "protocol.json")
    key = manifest.pop("protocol")
    plan = read_json(base / "splits.json")
    code = {f.name: file_hash(f) for f in sorted(Path(__file__).parent.glob("*.py"))}
    if (
        key != completed["protocol"]
        or key[:16] != base.name
        or key != object_hash(manifest)
        or manifest["synthetic"]
        or manifest["cohort"] != "internal"
        or manifest["code"] != code
        or manifest["dependencies"] != implementation_hash()
        or manifest["weights_sha256"] != cfg.model.weights_sha256
        or manifest["preprocessing"] != cfg.as_dict()["preprocessing"]
        or plan["hash"] != manifest["split"]
        or object_hash({k: v for k, v in plan.items() if k != "hash"}) != plan["hash"]
        or file_hash(base / "summary.json") != completed["summary"]
    ):
        raise DataError("Internal run, implementation or configuration mismatch")
    summary = read_json(base / "summary.json")
    if len(plan["folds"]) != summary["folds"] or not plan["folds"]:
        raise DataError("Incomplete internal experiment")
    folders = []
    for f in plan["folds"]:
        path = base / "folds" / f"{f['seed']}_{f['fold']}"
        marker = read_json(path / "complete.json")
        if (
            marker["key"] != object_hash([key, f, manifest["variants"], manifest["epochs"]])
            or marker["checksum"] != object_hash(marker["body"])
            or marker["checksum"] != summary["fold_checksums"][path.name]
        ):
            raise DataError("Invalid internal fold")
        for name in METHODS:
            if file_hash(path / f"{name}.npz") != marker["body"]["hashes"][name]:
                raise DataError("Model checksum mismatch")
        folders.append(path)
    return base, folders, summary


def encode(images, encoder):
    images = images.astype(np.float32)
    batch = torch.from_numpy(images)
    deep = encoder.encode_images(batch[None])[0]
    local = local_descriptors(batch)
    eligible(local[None, :, -1])
    spatial = torch.cat((deep, local), dim=1).numpy()
    return np.r_[patient(images, spatial), context(images)]


def features(cfg, records, hashes, root, cache):
    encoder = (
        MRIEncoder(replace(cfg.model, feature_set="multiscale_contrast"), cfg.path(cfg.model.weights))
        .to(choose_device(cfg))
        .eval()
    )
    good, bad, values = [], [], []
    for n, rec in enumerate(records, 1):
        pid = rec["patient_id"]
        paths = {k: root / v for k, v in rec["sequences"].items()}
        for key, path in paths.items():
            if file_hash(path) != hashes[rec["sequences"][key]]:
                raise DataError("UCSF source changed. Verify source files.")
        dest = cache / f"{pid}.npz"
        meta = dest.with_suffix(".json")
        try:
            if meta.is_file():
                if read_json(meta)["hash"] != file_hash(dest):
                    raise ValueError("External cache mismatch")
                with np.load(dest, allow_pickle=False) as arr:
                    vector = arr["features"]
            else:
                with TemporaryDirectory() as tmp:
                    output = Path(tmp) / "volume.npz"
                    preprocess(paths, cfg.preprocessing, output)
                    with np.load(output, allow_pickle=False) as arr:
                        vector = encode(arr["images"], encoder)
                save_npz(dest, features=vector)
                write_json(meta, dict(hash=file_hash(dest)))
            if vector.shape != (1997,) or not np.isfinite(vector).all():
                raise ValueError("Invalid descriptors")
            good.append(rec)
            values.append(vector)
        except DataError as exc:
            bad.append(dict(patient_id=pid, reason=str(exc)))
        if n % 10 == 0:
            print(f"UCSF QC {n}/{len(records)}", flush=True)
    csv(cache / "qc_exclusions.csv", bad, columns=["patient_id", "reason"])
    if len({r["label"] for r in good}) != 2:
        raise DataError("Need both external classes after QC")
    return good, np.stack(values), bad


def evaluate(cfg):
    base, folders, summary = snapshot(cfg)
    records, hashes, root = audit(cfg)
    signature = object_hash([hashes, base.name, str(choose_device(cfg)), str(torch.__version__)])[:16]
    cache = cfg.path("artifacts/ucsf") / signature
    good, x, bad = features(cfg, records, hashes, root, cache)
    out = base / "external" / signature
    scores, rows = {}, []
    for name in METHODS:
        predictions = []
        for folder in folders:
            with np.load(folder / f"{name}.npz", allow_pickle=False) as model:
                predictions.append(predict(name, x, model))
        scores[name] = np.mean(predictions, axis=0)
    ids = [r["patient_id"] for r in good]
    y = np.array([r["label"] for r in good])
    frames = {}
    for name, p in scores.items():
        frames[name] = pd.DataFrame(dict(y=y, p=p, decision=(p >= 0.5).astype(int)), index=ids)
        m = classification_metrics(y, p)
        internal = summary["metrics"][name]
        rows.append(
            dict(
                model=name,
                **m,
                internal_auroc=internal["auroc"],
                internal_accuracy=internal["accuracy"],
                auc_drop=internal["auroc"] - m["auroc"],
                auroc_ci=np.quantile(bootstrap(y, p, 2000), [0.025, 0.975]),
                accuracy_ci=wilson(m["tp"] + m["tn"], len(y)),
            )
        )
    csv(out / "T08_external.csv", external_table(summary["metrics"], rows))
    csv(out / "all_external.csv", rows)
    csv(out / "predictions.csv", pd.DataFrame(dict(patient_id=ids, label=y, **scores)))
    csv(out / "qc_exclusions.csv", bad, columns=["patient_id", "reason"])
    csv(out / "statistics.csv", comparisons(frames))
    confusion_panel(out, frames)
    curves(
        out,
        {k: frames[k] for k in MAIN},
        "UCSF-PDGM · mean probability across all internal models",
        "S07_external",
    )
    write_json(
        out / "summary.json",
        dict(
            source=SOURCE,
            revision=REV,
            internal_run=base.name,
            models_per_method=len(folders),
            candidates=len(records),
            passed=len(ids),
            qc_excluded=len(bad),
            metrics=rows,
        ),
    )
    main = next(row for row in rows if row["model"] == "pact")
    print(
        f"UCSF | {len(ids)}/{len(records)} passed QC | PACT accuracy {main['accuracy']:.2%} | AUROC {main['auroc']:.4f}"
    )
    print(out / "T08_external.csv")


def main(command, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pact.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.dry_run:
            print(
                command,
                "Internal PACT occlusion" if command == "explain" else "UCSF-PDGM v5",
                ", ".join(METHODS) if command == "external-evaluate" else "no fitting",
            )
            return
        torch.set_num_threads(2)
        with threadpool_limits(1, user_api="blas"):
            if command == "explain":
                base, folders, _ = snapshot(cfg)
                image_sensitivity(cfg, base, folders)
            elif command == "external-audit":
                audit(cfg)
            else:
                evaluate(cfg)
    except (OSError, ValueError, KeyError, PactError) as e:
        parser.exit(1, f"UCSF: {e}\n")
