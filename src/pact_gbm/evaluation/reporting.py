from pathlib import Path

import pandas as pd

from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.evaluation.plots import anchor_plot, fidelity_plot, forest_plot, prediction_plots
from pact_gbm.evaluation.statistics import holm, paired_bootstrap, permutation_test
from pact_gbm.exceptions import DataError
from pact_gbm.models.registry import ABLATIONS, CONTROLS, MAIN
from pact_gbm.utils.io import read_json, write_json

TABLE_SCHEMAS = {
    "T1_cohort": ["cohort", "stage", "unique_patients", "class_counts"],
    "T2_main": ["method", "cohort", "n", "auroc", "auprc", "balanced_accuracy", "brier", "mcc"],
    "T3_ablations": ["method", "fold", "seed", "metrics"],
    "T4_anchors": ["method", "anchor_fraction", "anchor_counts", "active_pathways", "auroc"],
    "T5_controls": ["method", "fold", "seed", "control_matching", "metrics"],
    "T6_fidelity": ["pathway", "n", "weight", "valid", "prediction_variance", "mse_ratio", "spearman_rho", "undefined_reason"],
    "T7_resources": ["method", "fold", "seed", "trainable", "frozen", "runtime", "teacher_cost"],
    "T8_fairness": ["method", "fold", "seed", "split_hash", "feature_hashes", "target_bank_hash", "excluded", "missing"],
}


def report(runs_root: Path) -> dict:
    root = runs_root.parent
    table_dir = root / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    write_json(table_dir / "schemas.json", TABLE_SCHEMAS)
    runs = [read_json(p) for p in sorted(runs_root.glob("**/run.json"))]
    if not runs:
        (table_dir / "README.md").write_text("Belum ada hasil penelitian. Schema tersedia; jalankan eksperimen lalu ulangi report. Tidak ada metrik yang diimputasi.\n")
        return {"status": "no_runs", "schemas": str(table_dir / "schemas.json")}
    if len({r["synthetic"] for r in runs}) > 1:
        raise DataError("Synthetic and research runs cannot share a report")
    resources, fairness, anchors, ablations, controls, fidelity = [], [], [], [], [], []
    complete_frames = []
    seed_results = []
    incomplete = []
    for run in runs:
        path = Path(run["run_dir"])
        target = read_json(path / "targets.json")
        base = {"method": run["method"], "fold": run["fold"], "seed": run["seed"]}
        resources.append({**base, **run["parameters"], "runtime": run["runtime"], "target_seconds": run["target_seconds"], "teacher_cost": run.get("teacher"),
                          "feature_cache_bytes": run.get("feature_cache_bytes"), "fit_mri_patients": run.get("fit_mri_patients"),
                          "fit_rna_patients": run.get("fit_rna_patients"), "fit_anchor_patients": run.get("fit_anchor_patients")})
        fairness.append({**base, "split_hash": run["split_hash"], "feature_hashes": run["feature_hashes"],
                         "target_bank_hash": run["target_bank_hash"], "fit_ids": run["split"]["fit_ids"],
                         "rna_fit_ids": run["split"]["rna_fit_ids"], "config": run["config"]})
        anchors.append({**base, "anchor_fraction": target["anchor_fraction"], "anchor_counts": target["anchor_counts"],
                        "active_pathways": target["active_pathways"], "auroc": run["metrics_uncalibrated"]["auroc"]})
        if run["method"] in ABLATIONS:
            ablations.append({**base, "metrics": run["metrics_uncalibrated"]})
        if run["method"] in CONTROLS:
            controls.append({**base, "control_matching": target.get("control_matching"), "metrics": run["metrics_uncalibrated"]})
        if (path / "genomic_fidelity.json").exists():
            fidelity.extend([{**base, **row} for row in read_json(path / "genomic_fidelity.json")])
    for method in sorted({r["method"] for r in runs} - {"gene_only"}):
        selected = [r for r in runs if r["method"] == method and r["config"]["experiments"]["anchor_fraction"] == 1]
        if not selected:
            continue
        expected = {(f, s) for f in range(selected[0]["config"]["experiments"]["folds"]) for s in selected[0]["config"]["experiments"]["seeds"]}
        actual = {(r["fold"], r["seed"]) for r in selected}
        if actual != expected or len(selected) != len(expected):
            incomplete.append({"method": method, "reason": "incomplete_or_duplicate_prespecified_folds_seeds", "missing": sorted(expected-actual)})
            continue
        frames = [pd.read_csv(Path(r["run_dir"]) / "predictions_internal.csv") for r in selected]
        frame = pd.concat(frames, ignore_index=True)
        if frame.duplicated(["patient_id", "seed"]).any():
            raise DataError("More than one internal OOF prediction per patient per seed")
        if (frame.groupby("patient_id").label.nunique() > 1).any():
            raise DataError("Conflicting patient labels across runs")
        for seed, subset in frame.groupby("seed"):
            seed_results.append({"method": method, "seed": int(seed), "cohort": "internal",
                                 **classification_metrics(subset.label.to_numpy(), subset.probability.to_numpy())})
        ensemble = frame.groupby(["patient_id", "label", "method", "cohort"], as_index=False)[["probability", "probability_calibrated"]].mean()
        complete_frames.append(ensemble)
        # External ensembles require the same complete set of fold/seed models for every patient.
        external_files = [Path(r["run_dir"]) / "predictions_external.csv" for r in selected]
        if all(p.exists() for p in external_files):
            ext = pd.concat([pd.read_csv(p) for p in external_files], ignore_index=True)
            if (ext.groupby("patient_id").size() != len(expected)).any():
                raise DataError("External ensemble has missing patient/model predictions")
            for seed, subset in ext.groupby("seed"):
                per_seed = subset.groupby(["patient_id", "label"], as_index=False).probability.mean()
                seed_results.append({"method": method, "seed": int(seed), "cohort": "external",
                                     **classification_metrics(per_seed.label.to_numpy(), per_seed.probability.to_numpy())})
            complete_frames.append(ext.groupby(["patient_id", "label", "method", "cohort"], as_index=False)[["probability", "probability_calibrated"]].mean())
    metrics, comparisons = [], []
    provenance = {"run_checkpoint_hashes": [r["checkpoint_hash"] for r in runs], "synthetic": runs[0]["synthetic"],
                  "internal_ensemble": "mean OOF probability across prespecified seeds per patient",
                  "external_ensemble": "mean probability across all prespecified outer-fold/seed models"}
    if complete_frames:
        combined = pd.concat(complete_frames, ignore_index=True)
        combined.to_csv(table_dir / "ensemble_predictions.csv", index=False)
        for cohort, data in combined.groupby("cohort"):
            for method, group in data.groupby("method"):
                for state, column in [("uncalibrated_primary", "probability"), ("validation_temperature_or_identity", "probability_calibrated")]:
                    metrics.append({"method": method, "cohort": cohort, "calibration_state": state,
                                    **classification_metrics(group.label.to_numpy(), group[column].to_numpy())})
            pivot = data.pivot(index="patient_id", columns="method", values="probability")
            labels = data.drop_duplicates("patient_id").set_index("patient_id").loc[pivot.index].label.to_numpy()
            if pivot.isna().any().any():
                raise DataError("Primary comparison requires identical patient sets; no silent intersection")
            cohort_provenance = dict(provenance)
            if "pact_gbm" in pivot:
                cfg = runs[0]["config"]["experiments"]
                boot = paired_bootstrap(labels, {k: pivot[k].to_numpy() for k in pivot}, "pact_gbm", cfg["bootstrap_resamples"])
                write_json(table_dir / f"bootstrap_{cohort}.json", boot)
                cohort_provenance["confidence_intervals"] = {"auroc": boot.get("auroc", {}), "auprc": boot.get("auprc", {})}
                tests = []
                for comparator in [x for x in MAIN if x != "pact_gbm"]:
                    if comparator not in pivot:
                        tests.append({"comparator": comparator, "p_value": None, "reason": "unavailable_or_incomplete"})
                    else:
                        value = permutation_test(labels, pivot.pact_gbm.to_numpy(), pivot[comparator].to_numpy(), cfg["permutations"])
                        ci = boot.get("paired_difference", {}).get(comparator, [None, None])
                        tests.append({"comparator": comparator, **value, "ci_low": ci[0], "ci_high": ci[1]})
                adjusted = holm([x["p_value"] for x in tests], family_size=7)
                for row, p in zip(tests, adjusted):
                    comparisons.append({"cohort": cohort, **row, "holm_p": p})
            prediction_plots(data, root / "figures" / cohort, cohort_provenance)
    output_tables = {"T2_main": metrics, "T3_ablations": ablations, "T4_anchors": anchors, "T5_controls": controls,
                     "T6_fidelity": fidelity, "T7_resources": resources, "T8_fairness": fairness}
    audit_path = root / "audits/audit.json"
    if audit_path.exists():
        output_tables["T1_cohort"] = read_json(audit_path)["flow"]
    for name, values in output_tables.items():
        write_json(table_dir / (name+".json"), values)
        if isinstance(values, list) and values:
            pd.json_normalize(values).to_csv(table_dir / (name+".csv"), index=False)
    write_json(table_dir / "paired_comparisons.json", comparisons)
    write_json(table_dir / "per_seed_ensembles.json", seed_results)
    write_json(table_dir / "provenance.json", provenance)
    if comparisons:
        comparable = pd.DataFrame([r for r in comparisons if r.get("ci_low") is not None])
        forest_plot(comparable, root / "figures/paired_differences", provenance)
    if anchors and len({x["anchor_fraction"] for x in anchors}) > 1:
        anchor_plot(pd.DataFrame(anchors), root / "figures/anchor_fractions", provenance)
    if fidelity:
        fidelity_plot(pd.DataFrame(fidelity), root / "figures/genomic_fidelity", provenance)
    result = {"runs": len(runs), "primary_complete_methods": len(complete_frames), "incomplete": incomplete,
              "synthetic": runs[0]["synthetic"], "tables": str(table_dir)}
    write_json(table_dir / "report_status.json", result)
    return result
