"""Offline command-line entry point for the manuscript protocol."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from pact_gbm.config import load_config
from pact_gbm.exceptions import PactError, DataError
from pact_gbm.utils.io import write_json, read_json, clean_json
from pact_gbm.utils.hashing import file_hash

REPORT = ["pathways", "statistics", "tables", "figures", "report"]
COMMANDS = [
    "cache-multiscale",
    "cache-spatial",
    "internal",
    "doctor",
    "audit",
    "prepare",
    "split",
    "test",
    "smoke",
    "cache",
    "pilot",
    "train",
    "ablation",
    "sensitivity",
    "tune",
    "lock",
    "external",
    "status",
    "all",
    "preflight",
    *REPORT,
]


def parser():
    p = argparse.ArgumentParser(description="PACT-GBM · local patient-level experiments")
    sub = p.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        q = sub.add_parser(name)
        default_config = {"smoke": "configs/smoke.yaml", "internal": "configs/internal_200.yaml"}.get(
            name, "configs/default.yaml"
        )
        if name == "cache-multiscale":
            default_config = "configs/internal_multiscale.yaml"
        if name == "cache-spatial":
            default_config = "configs/internal_spatial.yaml"
        q.add_argument("--config", default=default_config)
        if name == "internal":
            q.add_argument(
                "--report-only", action="store_true", help="Read completed internal OOF files without fitting"
            )
            q.add_argument(
                "--one-seed",
                action="store_true",
                help="Use the first split seed only, in a separate output directory",
            )
            q.add_argument("--budget", type=int, help="Number of inner optimizer configurations, default 1")
            q.add_argument(
                "--core",
                action="store_true",
                help="Only MM-MoE and PACT, reusing the same jobs in a later full run",
            )
            profiles = q.add_mutually_exclusive_group()
            profiles.add_argument(
                "--paired-rank",
                action="store_true",
                help="Train a new MRI ranker with fit-only RNA pairing and matched controls.",
            )
            profiles.add_argument(
                "--stacked",
                action="store_true",
                help="Fit nonnegative logistic stacking from Spatial inner OOF. No neural retraining.",
            )
            profiles.add_argument(
                "--hybrid",
                action="store_true",
                help="Fit shared MRI classifiers using completed Spatial jobs only. No neural retraining.",
            )
            profiles.add_argument(
                "--spatial",
                action="store_true",
                help="Compare local MRI descriptors with multiscale contrast using inner folds",
            )
            profiles.add_argument(
                "--balanced", action="store_true", help="Fit separate class weights for each training branch"
            )
            profiles.add_argument(
                "--regularized",
                action="store_true",
                help="Use cached multiscale features, inner checkpoint selection and calibrated soft voting",
            )
            profiles.add_argument(
                "--multiscale",
                action="store_true",
                help="Compare three MRI feature sets by inner CV using the dedicated cache",
            )
        q.add_argument("--dry-run", action="store_true")
        q.add_argument(
            "--resume",
            action="store_true",
            help="Reuse matching completed jobs and last checkpoints (automatic)",
        )
        if name in REPORT + ["status", "sensitivity"]:
            q.add_argument("--preflight", action="store_true")
        if name in ["audit", "pathways"]:
            q.add_argument("--all", action="store_true")
        if name == "split":
            q.add_argument("--outer-folds", type=int)
            q.add_argument("--inner-folds", type=int)
            q.add_argument("--seeds", nargs="+", type=int)
        if name == "smoke":
            q.add_argument("--epochs", type=int, choices=[1, 2], default=2)
        if name == "pilot":
            q.add_argument("--seed", type=int, default=17)
            q.add_argument("--fold", type=int, default=0)
        if name in ["train", "preflight"]:
            q.add_argument(
                "--models",
                nargs="+",
                choices=[
                    "mri_only",
                    "mm_moe",
                    "paired_kd",
                    "pact_gbm",
                    "adapted_mm_moe",
                    "generic_paired_kd",
                    "adapted_mm_ef",
                    "adapted_mm_lf",
                ],
            )
            q.add_argument("--protocol", choices=["nested_cv"], default="nested_cv")
        if name in ["tune", "all", "train", "ablation", "lock", "external", *REPORT]:
            q.add_argument("--budget", type=int)
        if name in ["tune", "all"]:
            q.add_argument("--scope", choices=["development"], default="development")
        if name in ["ablation", "all"]:
            q.add_argument("--preset", choices=["mandatory"] if name == "ablation" else ["manuscript"])
        if name == "sensitivity":
            q.add_argument("--anchors", type=float, nargs="+")
        if name == "all":
            q.add_argument("--include-external", action="store_true")
        if name == "external":
            q.add_argument("--locked", action="store_true", required=True)
    return p


def doctor(cfg):
    import torch
    from pact_gbm.utils.reproducibility import environment_report

    info = environment_report()
    info.update(
        executable=sys.executable,
        pip=subprocess.check_output([sys.executable, "-m", "pip", "--version"], text=True).strip(),
        ram=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        disk_free=shutil.disk_usage(cfg.project_root).free,
        weights_verified=cfg.path(cfg.model.weights).is_file()
        and file_hash(cfg.path(cfg.model.weights)) == cfg.model.weights_sha256,
    )
    if shutil.which("nvidia-smi"):
        info["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,memory.used,utilization.gpu", "--format=csv"],
            capture_output=True,
            text=True,
        ).stdout
    if torch.cuda.is_available():
        x = torch.ones((32, 32), device="cuda")
        info["cuda_matmul"] = float((x @ x).mean())
    write_json(cfg.path("reports/audit/environment.json"), info)
    return info


def safety(cfg):
    from pact_gbm.training.study import guard

    gate = guard(cfg)
    for file, signature in gate.get("source_stats", {}).items():
        st = Path(file).stat()
        if [st.st_size, st.st_mtime_ns, st.st_ctime_ns] != signature:
            raise DataError("Raw files changed since audit. Re-run audit --all")
    return gate


def audit_splits(cfg, plan):
    from pact_gbm.data.research_audit import csv
    from pact_gbm.data.manifests import read_manifest
    from pact_gbm.data.splits import assert_disjoint
    from pact_gbm.evaluation.metrics import classification_metrics
    import numpy as np

    dest = cfg.path("reports/audit")
    records = {r["patient_id"]: r for r in read_manifest(cfg.derived / "manifests/patients.json")}
    rows = []
    availability = []
    for outer in plan["folds"]:
        test = outer["test"]
        for inner in outer["inner"]:
            fit, val = inner["fit"], inner["test"]
            assert_disjoint(fit, val, test, plan["genes"])
            genes = plan["genes"] + [i for i in fit if records[i]["rna_sample_id"]]
            assert_disjoint(genes, val, test)
            rows.append(
                dict(
                    seed=outer["seed"],
                    fold=outer["fold"],
                    inner=inner["fold"],
                    fit=len(fit),
                    val=len(val),
                    test=len(test),
                    rna=len(genes),
                    overlap=0,
                    strata=inner["strata"],
                )
            )
        fit = outer["fit"]
        for pid in test:
            flag = bool(records[pid]["rna_sample_id"])
            pool = [records[p]["label"] for p in fit if bool(records[p]["rna_sample_id"]) == flag]
            prob = np.mean(pool or [records[p]["label"] for p in fit])
            availability.append(
                dict(patient_id=pid, y=records[pid]["label"], p=prob, seed=outer["seed"], fold=outer["fold"])
            )
    csv(dest / "split_integrity.csv", rows)
    csv(dest / "availability_predictions.csv", availability)
    import pandas as pd

    d = pd.DataFrame(availability).groupby("patient_id").mean()
    report = dict(
        split_hash=plan["hash"],
        folds=len(plan["folds"]),
        inner_partitions=len(rows),
        overlap=0,
        availability_only_diagnostic=classification_metrics(d.y, d.p),
        prediction_modalities=["MRI"],
    )
    write_json(dest / "leakage_audit.json", report)
    return report


def smoke(cfg):
    from pact_gbm.smoke import run_smoke
    from pact_gbm.utils.hashing import implementation_hash

    cfg.output = str(cfg.path(cfg.output) / implementation_hash()[:12])
    result = run_smoke(cfg)
    write_json(cfg.path("outputs/smoke/latest.json"), result)
    return result


def tests():
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    subprocess.run([str(Path(sys.executable).with_name("ruff")), "check", "."], check=True)


def execute(a):
    ensemble = getattr(a, "hybrid", False) or getattr(a, "stacked", False)
    if ensemble and a.report_only:
        raise DataError("Ensemble profiles fit MRI classifiers. Omit --report-only.")
    rank = getattr(a, "paired_rank", False)
    if rank and (a.report_only or a.core):
        raise DataError("Paired ranking includes its own matched controls. Omit --core and --report-only.")
    if getattr(a, "spatial", False) or ensemble or rank:
        if a.config not in {"configs/internal_200.yaml", "configs/internal_spatial.yaml"}:
            raise DataError("Use a Spatial profile independently of a custom --config")
        a.config = "configs/internal_spatial.yaml"
    if getattr(a, "balanced", False):
        if a.config not in {"configs/internal_200.yaml", "configs/internal_balanced.yaml"}:
            raise DataError("Use --balanced or a custom --config independently")
        a.config = "configs/internal_balanced.yaml"
    if getattr(a, "regularized", False):
        if a.config not in {"configs/internal_200.yaml", "configs/internal_regularized.yaml"}:
            raise DataError("Use --regularized or a custom --config independently")
        a.config = "configs/internal_regularized.yaml"
    if getattr(a, "multiscale", False):
        if a.config not in {"configs/internal_200.yaml", "configs/internal_multiscale.yaml"}:
            raise DataError("Use --multiscale or a custom --config independently")
        a.config = "configs/internal_multiscale.yaml"
    cfg = load_config(a.config)
    cmd = a.command
    e = cfg.experiments
    if getattr(a, "budget", None) is not None:
        e.budget = a.budget
    if cmd == "split":
        if a.outer_folds is not None:
            e.folds = a.outer_folds
        if a.inner_folds is not None:
            e.inner_folds = a.inner_folds
        if a.seeds:
            e.split_seeds = a.seeds
    cfg.validate()
    if e.budget > 27:
        raise DataError("At most 27 distinct baseline configurations")
    if cmd == "cache-spatial" and not e.spatial_features:
        raise DataError("Use configs/internal_spatial.yaml")
    if e.spatial_features and cmd not in {"internal", "cache-spatial"}:
        raise DataError("Spatial descriptors are for internal runs only")
    if cfg.experiments.compare_mri_features and cmd not in {"internal", "cache-multiscale", "cache-spatial"}:
        raise DataError("Use run.py internal --multiscale")
    if cmd == "cache-multiscale" and not cfg.experiments.compare_mri_features:
        raise DataError("Expected the multiscale profile")
    if cmd in ("internal", "cache-multiscale", "cache-spatial"):
        if cfg.synthetic or cfg.data.external_manifest or not cfg.training.fixed_epochs:
            raise DataError("Use the internal fixed-epoch profile without an external manifest")
        if (
            cfg.training.max_epochs != 200
            or cfg.training.image_only_epochs != 10
            or cfg.training.auxiliary_ramp != 0
        ):
            raise DataError("internal requires 200 epochs with 10 MRI-only epochs and no auxiliary ramp")
        if not cfg.model.standardize_features or len(e.split_seeds) % 2 == 0:
            raise DataError("Internal study requires fit-only standardization and an odd number of seeds")
        if getattr(a, "one_seed", False):
            e.split_seeds = e.split_seeds[:1]
            cfg.output = str(Path(cfg.output) / "one_seed")
    if a.dry_run and rank:
        from pact_gbm.paired_rank.model import VARIANTS, STRENGTHS

        total = len(e.split_seeds) * e.folds
        return dict(
            command=cmd,
            variant="paired_rank",
            seeds=e.split_seeds,
            folds=e.folds,
            inner=e.inner_folds,
            methods=list(VARIANTS),
            neural_fits=0,
            optimizer_iteration_limit=200,
            classifier_fits=total
            * (len(VARIANTS) + e.inner_folds * (1 + (len(VARIANTS) - 1) * len(STRENGTHS))),
            writes=False,
        )
    if a.dry_run:
        estimate = {}
        if cmd == "internal":
            from pact_gbm.training.design import internal_methods, trial_count

            methods = internal_methods(a.core)
            trials = sum(trial_count(m, e.budget) for m in methods)
            estimate = dict(
                methods=methods,
                compare_mri_features=e.compare_mri_features,
                regularized=cfg.training.regularized,
                balance_branches=cfg.training.balance_branches,
                spatial_features=e.spatial_features,
                report_only=a.report_only,
                classical_fits=2 * len(e.split_seeds) * e.folds * (1 + e.inner_folds) if ensemble else 0,
                stack_fits=2 * len(e.split_seeds) * e.folds if a.stacked else 0,
                fits=0
                if a.report_only or ensemble
                else len(e.split_seeds) * e.folds * (len(methods) + e.inner_folds * trials),
            )
        return dict(
            **estimate,
            epochs=cfg.training.max_epochs,
            image_only_epochs=cfg.training.image_only_epochs,
            command=cmd,
            seeds=e.split_seeds,
            folds=e.folds,
            inner=e.inner_folds,
            budget=e.budget,
            writes=False,
            options=vars(a),
        )
    if cmd == "test":
        tests()
        return {"tests": "PASS"}
    if cmd == "status":
        root = cfg.path(cfg.output)
        if a.preflight:
            root = root / "preflight"
        return dict(
            gate=read_json(cfg.path("reports/audit/gate.json"))["development"]
            if cfg.path("reports/audit/gate.json").exists()
            else "NOT_RUN",
            studies=[
                dict(
                    directory=str(d),
                    complete=sum(1 for _ in d.rglob("complete.json")),
                    oof=sorted(p.stem for p in (d / "oof").glob("*.csv")),
                    locked=(d / "lock.json").exists(),
                )
                for d in (root / "development").glob("*")
            ],
        )
    if cmd in ("doctor", "all"):
        info = doctor(cfg)
        if cmd == "doctor":
            return info
        print(info, flush=True)
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(3)
    with threadpool_limits(1, user_api="blas"):
        from pact_gbm.data.research_audit import inspect_all
        from pact_gbm.data.prepare import prepare
        from pact_gbm.data.feature_cache import extract_features
        from pact_gbm.training.study import Study, split_plan, MAIN, ABL, ALIASES
        from pact_gbm.training.design import development, sensitivity, FRACTIONS
        from pact_gbm.training.locking import external, lock

        if cmd in ("audit", "all"):
            gate = inspect_all(cfg)
            if gate["blockers"]:
                raise DataError(str(gate["blockers"]))
            if cmd == "audit":
                return gate
        if cmd == "smoke":
            cfg.training.max_epochs = a.epochs
            return smoke(cfg)
        gate = safety(cfg)
        if cmd == "cache-spatial":
            from pact_gbm.data.spatial import extract_spatial

            return extract_spatial(cfg, split_plan(cfg, save=False))
        if cmd == "cache-multiscale":
            from pact_gbm.data.multiscale import extract_multiscale

            return extract_multiscale(cfg, split_plan(cfg, save=False))
        if cmd == "external" and gate["external"] != "PASS":
            return dict(status="NEEDS_FILES", reason="UCSF-PDGM verified external manifest and MRI")
        if cmd in ("prepare", "all"):
            result = prepare(cfg)
            if result["failed"]:
                raise DataError("QC failed, inspect audits/prepare.json")
            if cmd == "prepare":
                return {"patients": len(result["prepared"]), "rna": result["rna_patients"]}
        if cmd in ("split", "all"):
            counts = audit_splits(cfg, split_plan(cfg))
            if cmd == "split":
                return counts
        if cmd == "all":
            tests()
        if cmd in ("cache", "all"):
            result = extract_features(cfg)
            if cmd == "cache":
                return result
        if cmd == "all":
            smoke(load_config("configs/smoke.yaml"))
        if cmd == "internal":
            from pact_gbm.evaluation.internal import internal_report
            from pact_gbm.training.design import internal_methods

            if rank:
                from pact_gbm.paired_rank.experiment import run

                return run(Study(cfg, internal=True, report_only=True), resume=a.resume)
            reuse_only = a.report_only or ensemble
            if not reuse_only and not torch.cuda.is_available():
                raise DataError("CUDA unavailable for research training")
            study = Study(cfg, internal=True, report_only=reuse_only)
            if not reuse_only:
                development(study, internal_methods(a.core))
            return internal_report(study, core=a.core, hybrid=a.hybrid, stacked=a.stacked)
        if cmd not in REPORT and cmd != "external" and not torch.cuda.is_available():
            raise DataError("CUDA unavailable for research training. Use smoke for CPU verification.")
        study = Study(cfg, cmd == "preflight" or getattr(a, "preflight", False))
        if cfg.data.external_manifest:
            # External files can arrive after lock. Check the complete development fingerprint
            # with the external manifest field removed, keeping the real external gate intact.
            from pact_gbm.utils.hashing import array_hash, object_hash

            config = cfg.as_dict()
            config["data"]["external_manifest"] = None
            study.fingerprint = object_hash(
                [
                    study.plan["hash"],
                    study.code,
                    study.env,
                    config,
                    array_hash(study.x(study.plan["ids"])),
                    study.y(study.plan["ids"]),
                    study.rna,
                ]
            )
        if cmd in ("pilot", "all"):
            seed, fold = getattr(a, "seed", e.split_seeds[0]), getattr(a, "fold", 0)
            if seed not in e.split_seeds or not 0 <= fold < e.folds:
                raise DataError("Unknown pilot split")
            rows = study.pilot(seed, fold)
            if cmd == "pilot":
                return rows
        if (study.root / "external_receipt.json").exists() and cmd in (
            "train",
            "tune",
            "all",
            "ablation",
            "sensitivity",
            "lock",
        ):
            raise DataError("External evaluation already recorded. Read saved statistics or report.")
        if cmd in ("train", "preflight", "tune", "all", "ablation"):
            models = MAIN + ABL if cmd in ("all", "ablation", "preflight") else MAIN
            if getattr(a, "models", None):
                models = [ALIASES.get(m, m) for m in a.models]
            development(study, models, cmd == "tune")
        if cmd in ("sensitivity", "all"):
            fractions = getattr(a, "anchors", None) or FRACTIONS
            if any(not 0 <= v <= 1 for v in fractions) or len({f"{v:.2f}" for v in fractions}) != len(
                fractions
            ):
                raise DataError("Invalid or colliding anchor fractions")
            if getattr(a, "preflight", False):
                study.cfg.experiments.seeds = study.cfg.experiments.seeds[:1]
            sensitivity(study, fractions, extra=cmd == "all")
        if cmd in ("lock", "all"):
            lock(study)
        if cmd == "external":
            return external(study)
        if cmd == "all" and a.include_external:
            print(external(study), flush=True)
        if cmd in REPORT + ["all", "preflight"]:
            from pact_gbm.evaluation.deliver import generate

            return generate(study, "all" if cmd == "preflight" else cmd)
        return {"status": "COMPLETE", "command": cmd}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = execute(args)
        print(json.dumps(clean_json(result), indent=2, allow_nan=False))
        if isinstance(result, dict) and result.get("profile") == "internal_paired_rank":
            print(
                f"PACT rank | {result['correct']}/{result['patients']} benar | akurasi {result['accuracy']:.2%} | AUROC {result['auroc']:.4f}",
                file=sys.stderr,
            )
            print(
                f"Akurasi {result['standing']['accuracy']} | AUROC {result['standing']['auroc']}",
                file=sys.stderr,
            )
            for key in ["vs_stacked", "vs_logistic", "vs_extra_trees", "vs_mri_only", "vs_shuffle"]:
                delta = result[key]
                if delta is not None:
                    print(
                        f"{key} | perubahan jumlah benar {delta['net_correct']:+d} | AUROC {delta['delta_auroc']:+.4f}",
                        file=sys.stderr,
                    )
            print(
                f"Transport aktif {result['active_refits']}/{result['total_refits']} | arsip {result['archive']['status']}",
                file=sys.stderr,
            )
            print(f"Laporan {result['results']}/report.md", file=sys.stderr)
        if isinstance(result, dict) and result.get("profile") == "internal_stacked":
            print(
                f"{result['predictor']} | {result['correct']}/{result['patients']} benar | "
                f"akurasi {result['accuracy']:.2%} | AUROC {result['auroc']:.4f}",
                file=sys.stderr,
            )
            print(
                f"Koefisien neural positif pada {result['neural_active_folds']}/{result['total_folds']} fold",
                file=sys.stderr,
            )
            delta = result["vs_mm_moe"]
            print(
                f"Selisih terhadap MM-MoE + stacking | {delta['delta_accuracy_pp']:+.2f} poin persentase | "
                f"AUROC {delta['delta_auroc']:+.4f}",
                file=sys.stderr,
            )
            for row in result["components"]:
                if row["component"] == "stacked":
                    continue
                print(
                    f"{row['component']} | {row['accuracy']:.2%} | AUROC {row['auroc']:.4f} | "
                    f"selisih akurasi stacking {row['stacked_minus_component_pp']:+.2f} poin persentase",
                    file=sys.stderr,
                )
            print(f"Laporan {result['results']}/report.md", file=sys.stderr)
        if isinstance(result, dict) and result.get("profile") == "internal_hybrid":
            row = next(r for r in result["components"] if r["component"] == "hybrid")
            print(
                f"PACT-GBM + ensemble MRI | {result['correct']}/{result['patients']} benar | "
                f"akurasi {result['accuracy']:.2%} | AUROC {result['auroc']:.4f}",
                file=sys.stderr,
            )
            print(
                f"Dibanding PACT Spatial | {row['corrected']} kesalahan terkoreksi | "
                f"{row['newly_wrong']} kesalahan baru | {row['delta_accuracy_pp']:+.2f} poin persentase",
                file=sys.stderr,
            )
            print(f"Laporan {result['results']}/report.md", file=sys.stderr)
        return 0
    except (PactError, OSError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
