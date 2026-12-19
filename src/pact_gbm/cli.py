import argparse
import json
import logging
from pathlib import Path

from pact_gbm.config import load_config
from pact_gbm.exceptions import DataError, PactError
from pact_gbm.utils.io import clean_json
from pact_gbm.utils.logging import configure_logging


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m pact_gbm", description="Offline-first reproducible PACT-GBM research")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["audit", "prepare", "extract-features", "make-splits", "smoke", "train", "evaluate", "experiment", "report", "benchmark", "export-mri", "predict-mri", "explain"]:
        command = sub.add_parser(name)
        command.add_argument("--config", default="configs/smoke.yaml" if name == "smoke" else "configs/data.yaml")
        if name == "audit":
            command.add_argument("--data-root")
        if name in {"prepare", "extract-features", "benchmark"}:
            command.add_argument("--limit", type=int)
        if name in {"prepare", "experiment"}:
            command.add_argument("--dry-run", action="store_true")
        if name in {"smoke", "extract-features", "train", "benchmark"}:
            command.add_argument("--device", choices=["cpu", "cuda", "auto"])
        if name == "smoke":
            command.add_argument("--output-root", help="Separate synthetic attempt directory under outputs/smoke")
        if name == "train":
            command.add_argument("--method", required=True)
            command.add_argument("--fold", type=int, required=True)
            command.add_argument("--seed", type=int, required=True)
            command.add_argument("--anchor-fraction", type=float)
            command.add_argument("--resume", action="store_true")
        if name in {"evaluate", "export-mri", "explain"}:
            command.add_argument("--run-dir", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--cohort", choices=["internal", "external"], required=True)
        if name == "experiment":
            command.add_argument("--suite", choices=["main", "ablation", "anchors", "controls"], required=True)
        if name == "report":
            command.add_argument("--runs-root", type=Path, default=Path("outputs/runs"))
        if name == "predict-mri":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--manifest", type=Path, required=True)
            command.add_argument("--output", type=Path, default=Path("outputs/predictions_mri.json"))
        if name == "explain":
            command.add_argument("--patient-id", required=True)
            command.add_argument("--pathway", type=int)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    configure_logging()
    try:
        independent = {"evaluate", "report", "export-mri", "predict-mri", "explain"}
        config = load_config(args.config) if args.command not in independent else None
        if getattr(args, "device", None):
            config.model.device = args.device
        if getattr(args, "anchor_fraction", None) is not None:
            config.experiments.anchor_fraction = args.anchor_fraction
        if getattr(args, "data_root", None):
            config.data.root = args.data_root
        if getattr(args, "output_root", None):
            config.output = args.output_root
        if config is not None:
            config.validate()
            if config.experiments.compare_mri_features:
                raise DataError("Use run.py internal --multiscale for the isolated internal cache")
        exit_code = 0
        if args.command == "audit":
            from pact_gbm.data.audit import audit
            result = audit(config)
            exit_code = result["exit_code"]
            result = {k: v for k, v in result.items() if k != "inventory"}
        elif args.command == "prepare":
            from pact_gbm.data.prepare import prepare
            result = prepare(config, args.limit, args.dry_run)
        elif args.command == "extract-features":
            from pact_gbm.data.feature_cache import extract_features
            result = extract_features(config, args.limit)
        elif args.command == "benchmark":
            from pact_gbm.training.runtime import benchmark
            result = benchmark(config, args.limit if args.limit is not None else 2)
        elif args.command == "make-splits":
            from pact_gbm.data.splits import make_splits
            result = make_splits(config)
        elif args.command == "smoke":
            from pact_gbm.smoke import run_smoke
            result = run_smoke(config, args.device or "cpu")
        elif args.command == "train":
            from pact_gbm.training.engine import train
            run = train(config, args.method, args.fold, args.seed, args.resume)
            result = {k: run[k] for k in ["run_dir", "synthetic", "epochs_completed", "runtime", "metrics_uncalibrated"]}
        elif args.command == "evaluate":
            from pact_gbm.evaluation.evaluate import evaluate
            result = evaluate(args.run_dir, args.cohort)
        elif args.command == "experiment":
            from pact_gbm.training.experiments import experiment
            result = experiment(config, args.suite, args.dry_run)
        elif args.command == "report":
            from pact_gbm.evaluation.reporting import report
            result = report(args.runs_root)
        elif args.command == "export-mri":
            from pact_gbm.evaluation.evaluate import export_mri
            result = export_mri(args.run_dir)
        elif args.command == "predict-mri":
            from pact_gbm.evaluation.evaluate import predict_export
            result = predict_export(args.checkpoint, args.manifest, args.output)
        elif args.command == "explain":
            from pact_gbm.evaluation.explainability import explain_run
            result = explain_run(args.run_dir, args.patient_id, args.pathway)
        print(json.dumps(clean_json(result), indent=2, allow_nan=False))
        return exit_code
    except (PactError, FileNotFoundError, ValueError, KeyError) as error:
        logging.error("%s", error)
        return 2
