from copy import deepcopy

from pact_gbm.config import Config
from pact_gbm.exceptions import DataError, UnavailableError
from pact_gbm.models.registry import ABLATIONS, CONTROLS, MAIN
from pact_gbm.utils.io import read_json, write_json


def experiment(config: Config, suite: str, dry_run: bool = False) -> dict:
    suites = {"main": MAIN, "ablation": ["adapted_mm_moe", "pact_gbm", *ABLATIONS],
              "controls": ["adapted_mm_moe", "paired_residual_only", *CONTROLS],
              "anchors": ["adapted_mm_moe", "pact_gbm"]}
    if suite not in suites:
        raise DataError(f"Unknown experiment suite {suite}")
    fractions = [1., .75, .5, .25, 0.] if suite == "anchors" else [config.experiments.anchor_fraction]
    jobs = [{"method": method, "fold": fold, "seed": seed, "anchor_fraction": fraction,
             "command": f"python -m pact_gbm train --method {method} --fold {fold} --seed {seed} --anchor-fraction {fraction}"}
            for fraction in fractions for method in suites[suite] for fold in range(config.experiments.folds)
            for seed in config.experiments.seeds]
    manifest_path = config.derived / "manifests/patients.json"
    records = read_json(manifest_path)["records"] if manifest_path.exists() else []
    prepared = sum(r["qc_status"] == "passed" for r in records)
    cached = sum(bool(r.get("feature_path")) for r in records)
    cohort_size = sum(len(r["sequences"]) == 4 and r["label"] is not None and not r["is_external"] for r in records)
    result = {"suite": suite, "dry_run": dry_run, "jobs": jobs, "number_of_jobs": len(jobs),
              "teacher_jobs": sum(j["method"] == "generic_paired_kd" for j in jobs)*config.experiments.inner_folds,
              "readiness": {"prepared_mri": prepared, "cached_mri": cached, "candidate_mri": cohort_size,
                            "splits_exist": (config.derived / "splits/splits.json").exists()},
              "approximate_storage_bytes": {"prepared_float32": cohort_size*16*4*224*224*4,
                                            "frozen_cache_float16": cohort_size*16*4*512*2},
              "dependencies": ["audit", "prepare all eligible MRI", "extract-features", "make-splits", "verified local weights"],
              "runtime_estimate": None, "runtime_reason": "No full research fold measurement yet"}
    if not dry_run:
        from pact_gbm.training.engine import train
        outcomes = []
        for job in jobs:
            current = deepcopy(config)
            current.experiments.anchor_fraction = job["anchor_fraction"]
            try:
                run = train(current, job["method"], job["fold"], job["seed"])
                outcomes.append({**job, "status": "completed", "run_dir": run["run_dir"]})
            except UnavailableError as error:
                outcomes.append({**job, "status": "unavailable", "reason": str(error)})
        result["outcomes"] = outcomes
        write_json(config.path(config.output) / f"{suite}_suite.json", result)
    return result
