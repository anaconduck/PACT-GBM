"""Internal nested-CV reports. Never evaluate the outer test set by epoch."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from pact_gbm.data.research_audit import csv
from pact_gbm.evaluation.integrity import inspect_jobs
from pact_gbm.evaluation.manuscript import bootstrap, classification, pathways, table, wilson
from pact_gbm.evaluation.plots import plt, save_figure
from pact_gbm.exceptions import DataError
from pact_gbm.training.design import (
    internal_methods,
    trial_count,
    feature_candidates,
    directory,
    selection_key,
    configured,
)
from pact_gbm.utils.hashing import object_hash, file_hash
from pact_gbm.training.study import ABL, guard, youden
from pact_gbm.training.operating_point import calibrate, inner_choice
from pact_gbm.utils.io import atomic_path, read_json, write_json

LABELS = {
    "mri_only": "MRI only",
    "adapted_mm_ef": "Early fusion",
    "late_logits": "Late fusion",
    "dense_attention": "Dense attention",
    "adapted_mm_moe": "Adapted MM-MoE",
    "generic_paired_kd": "Paired KD",
    "pact_gbm": "PACT-GBM",
}
TEAL = "#00796b"
BLUE = "#2955a5"


def check_thresholds(study, methods):
    """Recompute the operating points without any outer-test outcomes."""
    rows = []
    regularized = getattr(study, "cfg", None) is not None and study.cfg.training.regularized
    for f in study.plan["folds"]:
        for method in methods:
            base = directory(study) / f"{f['seed']}_{f['fold']}" / method
            selected = read_json(base / "selection.json")["best"]
            refit = read_json(base / "refit" / "complete.json")
            ids, probabilities, runs = [], [], []
            if len(selected["jobs"]) != len(f["inner"]):
                raise DataError(f"Missing inner fold for {method}")
            for job, cut in zip(selected["jobs"], f["inner"]):
                run = Path(job)
                meta = read_json(run / "complete.json")
                if (
                    run.parent.parent != base
                    or meta["method"] != method
                    or meta["seed"] != f["seed"]
                    or meta["fit"] != cut["fit"]
                    or meta["val"] != cut["test"]
                    or meta["config_hash"] != refit["config_hash"]
                ):
                    raise DataError(f"Invalid inner selection for {method}")
                runs.append(meta)
                ids.extend(meta["val"])
                probabilities.extend(meta["p"])
            if sorted(ids) != f["fit"]:
                raise DataError(f"Incomplete inner OOF coverage for {method}")
            if regularized:
                threshold = 0.5
                p, choice = inner_choice(runs, study.y(ids))
                calibration = choice["calibration"]
                if (
                    choice["epochs"] != selected["epochs"]
                    or choice["epochs"] != refit["selected"]
                    or not np.isclose(choice["inner_loss"], selected["inner_loss"], atol=1e-12, rtol=0)
                    or not np.isclose(np.mean((p - study.y(ids)) ** 2), selected["brier"], atol=1e-12, rtol=0)
                    or selected["calibration"] != calibration
                    or refit["calibration"] != calibration
                    or not np.allclose(calibrate(refit["raw_p"], calibration), refit["p"], rtol=0, atol=1e-12)
                ):
                    raise DataError(f"Inconsistent checkpoint or calibration for {method}")
                rows.append(
                    dict(
                        model=method,
                        seed=f["seed"],
                        fold=f["fold"],
                        checkpoint_epoch=choice["epochs"],
                        validation_loss=choice["inner_loss"],
                        threshold=threshold,
                        **calibration,
                    )
                )
            else:
                threshold = youden(study.y(ids), probabilities)
            if threshold != selected["threshold"] or threshold != refit["threshold"]:
                raise DataError(f"Refit threshold not derived from inner predictions for {method}")
    return rows


def selected_histories(study):
    """Use only the chosen inner fits, with no averaging over rejected candidates."""
    tr = study.cfg.training
    epochs = np.arange(1, tr.max_epochs + 1)
    rows = []
    fields = [
        f"{phase}_{metric}" for phase in ("train", "validation") for metric in ("loss", "accuracy", "auroc")
    ]
    for f in study.plan["folds"]:
        base = directory(study) / f"{f['seed']}_{f['fold']}" / "pact_gbm"
        jobs = read_json(base / "selection.json")["best"]["jobs"]
        if len(jobs) != len(f["inner"]):
            raise DataError("Incomplete inner selection")
        for job, inner in zip(jobs, f["inner"]):
            run = Path(job)
            meta = read_json(run / "complete.json")
            h = pd.read_csv(run / "history.csv")
            if (
                run.parent.parent != base
                or meta["method"] != "pact_gbm"
                or meta["seed"] != f["seed"]
                or meta["val"] != inner["test"]
                or meta["fit"] != inner["fit"]
                or not np.array_equal(h.epoch, epochs)
                or not np.array_equal(h.image_only_phase, epochs <= tr.image_only_epochs)
                or not np.isfinite(h[fields].to_numpy()).all()
            ):
                raise DataError(f"Inconsistent PACT history in {run}")
            rows.append(h[["epoch", *fields]].assign(seed=f["seed"], outer=f["fold"], inner=inner["fold"]))
    return pd.concat(rows, ignore_index=True)


def learning_curves(history, dest, info):
    by_epoch = history.groupby("epoch")
    panel, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for metric, label in (("accuracy", "Accuracy at 0.5"), ("loss", "MRI cross-entropy"), ("auroc", "AUROC")):
        fig, ax = plt.subplots(figsize=(8, 4))
        source = pd.DataFrame({"fits": by_epoch.size()})
        for phase, color in (("train", BLUE), ("validation", TEAL)):
            key = f"{phase}_{metric}"
            avg, sd = by_epoch[key].mean(), by_epoch[key].std()
            source[key], source[key + "_sd"] = avg, sd
            ax.plot(avg.index, avg, color=color, label=phase.capitalize())
            ax.fill_between(avg.index, (avg - sd).to_numpy(), (avg + sd).to_numpy(), color=color, alpha=0.12)
        ax.axvline(info["image_only_epochs"] + 0.5, color="0.45", ls=":", label="End of MRI-only phase")
        ax.set(xlabel="Epoch", ylabel=label, title="PACT-GBM · Inner folds · Mean ± SD")
        ax.legend(frameon=False)
        ax.grid(alpha=0.15)
        save_figure(fig, dest / f"{metric}_curve", source.reset_index(), info)
        if metric in ("accuracy", "loss"):
            target = axes[int(metric == "loss")]
            target.plot(source.index, source["train_" + metric], color=BLUE, label="Training")
            target.plot(source.index, source["validation_" + metric], color=TEAL, label="Validation")
            target.axvline(info["image_only_epochs"] + 0.5, color="0.45", ls=":")
            target.set(xlabel="Epoch", ylabel=label, title="PACT-GBM · Inner folds")
            target.grid(alpha=0.15)
            target.legend(frameon=False)
    save_figure(panel, dest / "accuracy_loss", history, info)


def performance(frames, dest, info):
    suffix = {"internal_hybrid": " + MRI ensemble", "internal_stacked": " + stacking"}.get(
        info.get("profile"), ""
    )
    no_neural = info.get("neural_active_folds") == 0
    rows, curves = [], []
    fig, ax = plt.subplots(figsize=(7, 6))
    for method, label in LABELS.items():
        if method not in frames:
            continue
        if no_neural and method != "pact_gbm":
            continue
        if no_neural:
            label = "MRI stacking"
        d = frames[method]
        fpr, tpr, _ = roc_curve(d.y, d.p, drop_intermediate=False)
        auc = roc_auc_score(d.y, d.p)
        curves.append(pd.DataFrame(dict(model=method, fpr=fpr, tpr=tpr, auroc=auc)))
        style = dict(color=TEAL, lw=2.6) if method == "pact_gbm" else dict(lw=1.3)
        ax.plot(fpr, tpr, label=f"{label}  {auc:.3f}", **style)
    ax.plot([0, 1], [0, 1], "--", color="0.55")
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Internal ROC · Out-of-fold MRI" + suffix,
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save_figure(fig, dest / "roc", pd.concat(curves, ignore_index=True), info)

    for method, d in frames.items():
        matrix = confusion_matrix(d.y, d.decision, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        low, high = wilson(tp + tn, len(d))
        rows.append(
            dict(
                model=method,
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                n=len(d),
                correct=tp + tn,
                accuracy=(tp + tn) / len(d),
                accuracy_low=low,
                accuracy_high=high,
            )
        )
        if method != "pact_gbm":
            continue
        fig, ax = plt.subplots(figsize=(5, 4))
        pct = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(pct, vmin=0, vmax=1, cmap="Blues")
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{count}\n{pct[i, j]:.1%}",
                ha="center",
                va="center",
                fontsize=14,
                color="white" if pct[i, j] > 0.55 else "#14283e",
            )
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Non-GBM", "GBM"],
            yticklabels=["Non-GBM", "GBM"],
            xlabel="Predicted",
            ylabel="Observed",
            title=("MRI stacking" if no_neural else f"PACT-GBM{suffix}") + f" · OOF · n = {len(d)}",
        )
        save_figure(fig, dest / "confusion_matrix", pd.DataFrame([rows[-1]]), info)
    return pd.DataFrame(rows)


def pairing_summary(study, frames):
    """Audit the skew in RNA availability after MRI inference, never as a feature."""
    rows = []
    for method, d in frames.items():
        for paired in [True, False]:
            subset = d[d.index.isin(study.rna) == paired]
            if subset.empty:
                continue
            tn, fp, fn, tp = confusion_matrix(subset.y, subset.decision, labels=[0, 1]).ravel()
            both = subset.y.nunique() == 2
            rows.append(
                dict(
                    model=method,
                    measured_pair=paired,
                    n=len(subset),
                    non_gbm=tn + fp,
                    gbm=tp + fn,
                    tn=tn,
                    fp=fp,
                    fn=fn,
                    tp=tp,
                    accuracy=(tn + tp) / len(subset),
                    sensitivity=tp / (tp + fn) if tp + fn else None,
                    specificity=tn / (tn + fp) if tn + fp else None,
                    auroc=roc_auc_score(subset.y, subset.p) if both else None,
                    reason=None if both else "single_class_subgroup",
                )
            )
    return rows


def ablation_plot(out, dest, info):
    ab = pd.read_csv(out / "table3_ablation.csv")
    ab = ab[ab.model != "pact_gbm"].sort_values("drop")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvline(0, ls=":", color="0.4")
    ax.hlines(np.arange(len(ab)), ab.drop_low, ab.drop_high, color=BLUE)
    ax.scatter(ab["drop"], np.arange(len(ab)), color=TEAL)
    ax.set(
        yticks=np.arange(len(ab)),
        yticklabels=ab.model.str.replace("_", " "),
        xlabel="AUROC difference (PACT-GBM minus variant)",
        title=(
            {"internal_hybrid": "MRI ensemble", "internal_stacked": "Stacking ablation"}.get(
                info.get("profile"), "Internal ablation"
            )
        )
        + " · Paired 95% bootstrap CI",
    )
    save_figure(fig, dest / "ablation", ab, info)


def comparisons(out, dest, info):
    if not info.get("core"):
        ablation_plot(out, dest, info)
    genes = pd.read_csv(out / "all_50_pathways.csv")
    if len(genes) != 50 or genes.pathway.nunique() != 50:
        raise DataError("Expected 50 distinct Hallmark pathways")
    if "weight" not in genes:
        return
    genes = genes.sort_values("weight")
    y = np.arange(len(genes))
    fig, (a, b) = plt.subplots(1, 2, sharey=True, figsize=(10, 13))
    a.barh(y, genes.weight, color=TEAL)
    a.set(
        yticks=y,
        yticklabels=genes.pathway.str.replace("HALLMARK_", "", regex=False),
        xlabel="Mean training weight",
    )
    a.tick_params(axis="y", labelsize=8)
    for key, name, color, offset in [("ridge", "Ridge", BLUE, -0.13), ("pact", "PACT-GBM", TEAL, 0.13)]:
        b.scatter(genes[key + "_rho"], y + offset, s=13, color=color, label=name)
    b.axvline(0, color="0.5", ls=":")
    b.set(xlim=(-1, 1), xlabel="Within-class rank correlation")
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
    a.set_title("Hallmark · Missing estimates omitted", fontsize=11)
    save_figure(fig, dest / "pathways", genes, info)


def verify_spatial_trial(study, base, method, fold, trial):
    """Recompute scores used to rank *all* candidates from the inner predictions."""
    from sklearn.metrics import balanced_accuracy_score

    cfg = configured(study.cfg, trial["params"])
    folder = base / object_hash(trial["params"])[:12]
    expected = [folder / str(cut["fold"]) for cut in fold["inner"]]
    if [Path(job) for job in trial["jobs"]] != expected:
        raise DataError("Incorrect spatial candidate job list")
    runs = []
    for path, cut in zip(expected, fold["inner"], strict=True):
        meta = read_json(path / "complete.json")
        if (
            meta["config_hash"] != object_hash(cfg.as_dict())
            or meta["method"] != method
            or meta["seed"] != fold["seed"]
            or meta["fit"] != cut["fit"]
            or meta["val"] != cut["test"]
            or meta["trace_hash"] != object_hash(meta["validation_trace"])
        ):
            raise DataError("Invalid spatial candidate provenance")
        runs.append(meta)
    ids = [pid for run in runs for pid in run["val"]]
    if sorted(ids) != fold["fit"]:
        raise DataError("Invalid spatial validation coverage")
    y = study.y(ids)
    p, choice = inner_choice(runs, y)
    scores = dict(
        auroc=roc_auc_score(y, p),
        brier=np.mean((p - y) ** 2),
        balanced=balanced_accuracy_score(y, p >= 0.5),
        accuracy=np.mean((p >= 0.5) == y),
        inner_loss=choice["inner_loss"],
    )
    if (
        trial["threshold"] != 0.5
        or trial["epochs"] != choice["epochs"]
        or trial.get("calibration") != choice["calibration"]
        or any(not np.isclose(trial[k], v, atol=1e-12, rtol=0) for k, v in scores.items())
    ):
        raise DataError("Spatial candidate metrics disagree with inner predictions")


def feature_choices(study, methods):
    rows = []
    for f in study.plan["folds"]:
        outer = directory(study) / f"{f['seed']}_{f['fold']}"
        winners = {}
        for method in methods:
            base = outer / method
            selection = read_json(base / "selection.json")
            chosen = selection["best"]
            trials = selection["trials"]
            if chosen != max(trials, key=lambda row: selection_key(row, True)):
                raise DataError("Inconsistent feature selection")
            if method not in ABL + ["pact_gbm"]:
                if tuple(row["params"]["feature_set"] for row in trials) != feature_candidates(study.cfg):
                    raise DataError("MRI feature candidates do not match the protocol")
            refit = read_json(base / "refit/complete.json")
            if object_hash(configured(study.cfg, chosen["params"]).as_dict()) != refit["config_hash"]:
                raise DataError("Feature selection does not match the outer refit")
            winners[method] = chosen["params"]["feature_set"]
            for candidate in trials:
                if study.cfg.experiments.spatial_features:
                    verify_spatial_trial(study, base, method, f, candidate)
                rows.append(
                    dict(
                        seed=f["seed"],
                        fold=f["fold"],
                        model=method,
                        feature_set=candidate["params"]["feature_set"],
                        selected=candidate == chosen,
                        inner_balanced_accuracy=candidate["balanced"],
                        inner_accuracy=candidate["accuracy"],
                        inner_auroc=candidate["auroc"],
                        inner_brier=candidate["brier"],
                    )
                )
        for method in ["pact_gbm", *ABL]:
            if method not in methods:
                continue
            parent = "mri_only" if method == "label_smoothing" else "adapted_mm_moe"
            if winners[parent] != winners[method]:
                raise DataError(f"Unmatched MRI features for {method}")
    return rows


def paired_changes(current, previous):
    """Paired descriptive changes, calculated after all outputs have been locked."""
    if (
        not current.index.is_unique
        or not previous.index.is_unique
        or set(previous.index) != set(current.index)
    ):
        raise DataError("Patient sets differ")
    old = previous.loc[current.index]
    if (
        not np.array_equal(old.y, current.y)
        or not old.decision.isin([0, 1]).all()
        or not current.decision.isin([0, 1]).all()
    ):
        raise DataError("Labels differ or decisions are invalid")
    before, now = old.decision == old.y, current.decision == current.y
    return dict(
        n=len(current),
        previous_correct=int(before.sum()),
        current_correct=int(now.sum()),
        corrected=int((~before & now).sum()),
        newly_wrong=int((before & ~now).sum()),
        delta_accuracy_pp=100 * float(now.mean() - before.mean()),
        delta_fp=int(((~now).astype(int) - (~before).astype(int))[current.y == 0].sum()),
        delta_fn=int(((~now).astype(int) - (~before).astype(int))[current.y == 1].sum()),
    )


def previous_profiles(study, current):
    rows = []
    profiles = ["internal_multiscale", "internal_regularized"]
    if study.cfg.experiments.spatial_features:
        profiles.append("internal_balanced")
    for profile in profiles:
        scope = "one_seed" if len(study.cfg.experiments.split_seeds) == 1 else "full"
        if profile == "internal_balanced" and not list(
            (study.cfg.path("results/" + profile) / scope / "budget_3").glob("*/summary.json")
        ):
            scope += "_core"
        folder = study.cfg.path("results/" + profile) / scope / "budget_3"
        for summary_path in sorted(folder.glob("*/summary.json")):
            source = summary_path.parent / "tables/patient_internal.csv"
            identity = dict(profile=profile, source=str(source))
            try:
                meta = read_json(summary_path)
                if (
                    meta["split_hash"] != study.plan["hash"]
                    or meta["profile"] != profile
                    or meta["seeds"] != study.cfg.experiments.split_seeds
                ):
                    continue
                frame = pd.read_csv(source)
                previous = frame[frame.model == "pact_gbm"].set_index("patient_id")
                change = paired_changes(current, previous)
                if change["previous_correct"] != meta["correct"] or change["n"] != meta["patients"]:
                    raise DataError("Historical patient predictions disagree with summary")
                rows.append(dict(**identity, status="matched", sha256=file_hash(source), **change))
            except (OSError, ValueError, KeyError, AttributeError, DataError) as exc:
                rows.append(dict(**identity, status="skipped", reason=str(exc)))
    return rows


def accuracy_summary(frame, seed_accuracy, *, targets=(88, 90)):
    n = len(frame)
    correct = int((frame.y == frame.decision).sum())
    lo, hi = wilson(correct, n)
    return dict(
        patients=n,
        correct=correct,
        accuracy=correct / n,
        accuracy_wilson_95=[lo, hi],
        seed_accuracy_min=float(min(seed_accuracy)),
        seed_accuracy_max=float(max(seed_accuracy)),
        targets=[
            dict(
                target=k / 100,
                required_correct=(k * n + 99) // 100,
                observed_reached=correct * 100 >= k * n,
                lower_bound_reached=lo >= k / 100,
            )
            for k in targets
        ],
    )


def joint_targets(summary, auroc):
    for row in summary["targets"]:
        row.update(
            auroc_target=0.90,
            auroc_reached=bool(auroc >= 0.90),
            both_reached=bool(row["observed_reached"] and auroc >= 0.90),
        )


def internal_report(study, *, core=False, hybrid=False, stacked=False):
    if hybrid and stacked:
        raise DataError("Choose a single ensemble profile")
    use_ensemble = hybrid or stacked
    cfg = study.cfg
    e = cfg.experiments
    runs = directory(study)
    methods = internal_methods(core)
    missing = [m for m in methods if not (runs / "oof" / f"{m}.csv").is_file()]
    if use_ensemble and (not e.spatial_features or not cfg.training.regularized):
        raise DataError("Hybrid requires the Spatial study")
    if missing and use_ensemble:
        option = " --core" if core else ""
        raise DataError(f"Missing Spatial OOF. Run python run.py internal --spatial{option} --resume first.")
    if missing:
        raise DataError("Resume internal training with the same options. Missing OOF: " + ", ".join(missing))
    scope = "one_seed" if len(e.split_seeds) == 1 else "full"
    profile = "internal_multiscale" if e.compare_mri_features else "internal_200"
    regularized = cfg.training.regularized
    if regularized:
        profile = "internal_regularized"
    if cfg.training.balance_branches:
        profile = "internal_balanced"
    if e.spatial_features:
        profile = "internal_spatial"
    if core:
        scope += "_core"
    fingerprint = study.fingerprint
    if use_ensemble:
        if stacked:
            from pact_gbm.evaluation.stacked import Stacked as Ensemble, protocol

            profile = "internal_stacked"
        else:
            from pact_gbm.evaluation.hybrid import Hybrid as Ensemble, protocol

            profile = "internal_hybrid"
        fingerprint = protocol(study)
    base = cfg.path("results/" + profile) / scope / f"budget_{e.budget}" / fingerprint[:16]
    out, dest = base / "tables", base / "figures"
    audit = inspect_jobs(study, out, methods)
    for method in methods:
        trials = trial_count(method, e.budget)
        if audit["by_method"][method] != len(study.plan["folds"]) * (1 + trials * e.inner_folds):
            raise DataError(f"Incomplete job audit for {method}")
    decisions = check_thresholds(study, methods)
    if regularized:
        csv(out / "epoch_selection.csv", decisions)
    if e.compare_mri_features:
        csv(out / "feature_selection.csv", feature_choices(study, methods))
    info = dict(
        profile=profile,
        core=core,
        methods=methods,
        protocol=study.fingerprint,
        split_hash=study.plan["hash"],
        seeds=e.split_seeds,
        image_only_epochs=cfg.training.image_only_epochs,
        epochs=cfg.training.max_epochs,
        threshold="inner sigmoid, mean >= 0.5" if regularized else "inner Youden, majority vote",
        population="internal only",
        runs=str(runs),
    )
    table(out, "table1_cohort_composition", [r for r in guard(cfg)["counts"] if r["subset"] != "E"])
    ensemble = None
    if stacked:
        prior = cfg.path("results/internal_hybrid") / scope / f"budget_{e.budget}"
        ensemble = Ensemble(study, out, previous_root=prior)
    elif hybrid:
        ensemble = Ensemble(study, out)
    frames = classification(study, out, methods=methods if core else None, hybrid=ensemble)
    if use_ensemble:
        info.update(ensemble.finish())
    if hybrid:
        info.update(threshold="mean hybrid probability >= 0.5", predictor="PACT-GBM + MRI ensemble")
    pathways(study, out)
    history = selected_histories(study)
    csv(out / "selected_inner_history.csv", history)
    learning_curves(history, dest, info)
    matrices = performance(frames, dest, info)
    csv(out / "confusion_matrices.csv", matrices)
    csv(out / "rna_availability.csv", pairing_summary(study, frames))
    comparisons(out, dest, info)
    sheets = [
        "table1_cohort_composition",
        "table2_classification_internal",
        "table3_ablation",
        "table5_pathways",
        "all_50_pathways",
        "confusion_matrices",
        "per_seed_internal",
        "rna_availability",
    ]
    if stacked:
        sheets.extend(["stack_components", "stack_coefficients"])
        reference = frames["adapted_mm_moe"]
        pact_frame = frames["pact_gbm"]
        paired = paired_changes(pact_frame, reference)

        def draws(frame):
            aligned = frame.loc[pact_frame.index]
            return bootstrap(aligned.y.to_numpy(), aligned.p.to_numpy(), e.bootstrap_resamples)

        info["vs_mm_moe"] = dict(
            **paired,
            delta_auroc_ci=np.quantile(draws(pact_frame) - draws(reference), [0.025, 0.975]).tolist(),
            delta_auroc=roc_auc_score(pact_frame.y, pact_frame.p) - roc_auc_score(reference.y, reference.p),
        )
    if hybrid:
        sheets.extend(["hybrid_components", "hybrid_selection"])
    if core:
        sheets.remove("table3_ablation")
    if e.compare_mri_features:
        sheets.append("feature_selection")
    if regularized:
        sheets.append("epoch_selection")
    pact = frames["pact_gbm"]
    if cfg.training.balance_branches:
        changes = previous_profiles(study, pact)
        if changes:
            csv(out / "profile_comparison.csv", changes)
            sheets.append("profile_comparison")
    seed_table = pd.read_csv(out / "per_seed_internal.csv")
    summary = accuracy_summary(
        pact,
        seed_table.loc[seed_table.model == "pact_gbm", "accuracy"],
        targets=(85, 86, 87, 88, 90) if use_ensemble else (85, 88, 90) if e.spatial_features else (88, 90),
    )
    if use_ensemble:
        joint_targets(summary, roc_auc_score(pact.y, pact.p))
    csv(out / "accuracy_targets.csv", summary["targets"])
    sheets.append("accuracy_targets")
    with atomic_path(base / "internal.xlsx") as tmp:
        with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
            for name in sheets:
                pd.read_csv(out / f"{name}.csv").to_excel(writer, sheet_name=name, index=False)
    correct = summary["correct"]
    low, high = summary["accuracy_wilson_95"]
    result = dict(
        **info,
        **summary,
        auroc=roc_auc_score(pact.y, pact.p),
        confusion=matrices.loc[matrices.model == "pact_gbm", ["tn", "fp", "fn", "tp"]].iloc[0].to_dict(),
        verified_jobs=audit["verified_jobs"],
        results=str(base),
    )
    rule = (
        "ambang 0,5 atas rerata probabilitas setelah kalibrasi sigmoid pada validasi internal. "
        "Checkpoint refit mengikuti minimum cross-entropy gabungan validasi internal. "
        "Profil eksploratif ini dirancang setelah hasil internal terdahulu ditinjau."
        if regularized
        else "suara mayoritas dengan ambang Youden dari validasi internal masing-masing fold."
    )
    if cfg.training.balance_branches:
        rule += (
            " Bobot kelas dihitung per cabang fit. Koefisien MRI, RNA dan joint masing-masing 1, 0,5 dan 0,5."
        )
    if core:
        rule += " Laporan terbatas pada MM-MoE dan PACT. Ablation dan uji hipotesis lengkap belum disertakan."
    if e.spatial_features:
        target85 = summary["targets"][0]
        chosen = pd.read_csv(out / "feature_selection.csv")
        counts = chosen.loc[(chosen.model == "pact_gbm") & chosen.selected, "feature_set"].value_counts()
        result["selected_representations"] = {
            name: int(counts.get(name, 0)) for name in feature_candidates(cfg)
        }
        rule += (
            f" Target 85% memerlukan {target85['required_correct']} prediksi benar. "
            + ("Target deskriptif tercapai." if target85["observed_reached"] else "Target belum tercapai.")
            + " Pilihan fitur mengikuti MM-MoE pada validasi internal. "
            + ", ".join(f"{name} dipilih {n} kali" for name, n in result["selected_representations"].items())
            + "."
        )
    title = "PACT-GBM"
    if hybrid:
        title = info["predictor"]
        rule = (
            "ambang 0,5 pada rerata probabilitas ensemble antarseed. "
            "Bobot bersama dipilih dari prediksi validasi internal MM-MoE. "
            f"Campuran dipakai pada {info['blended_folds']} dari {info['total_folds']} fold. "
            "Target bersama akurasi ≥85% dan AUROC ≥0,90 "
            + ("tercapai." if target85["both_reached"] else "belum tercapai.")
            + " Lihat hybrid_components.csv untuk membandingkan dengan model neural asal. "
            "Kurva epoch dan pathway hanya mengukur komponen neural. "
            "Profil ini eksploratif karena hasil cohort yang sama telah ditinjau selama pengembangan."
            + (" Evaluasi terbatas pada MM-MoE dan PACT." if core else "")
        )
    comparison = ""
    if stacked:
        title = info["predictor"]
        rule = (
            "ambang 0,5 pada rerata probabilitas stacking antarseed. "
            "Regresi logistik gabungan dipelajari dari prediksi validasi internal MM-MoE dan dua model MRI. "
            f"Koefisien neural positif pada {info['neural_active_folds']}/{info['total_folds']} fold. "
            f"Selisih terhadap MM-MoE dengan stacking yang sama sebesar {info['vs_mm_moe']['delta_accuracy_pp']:+.2f} poin persentase akurasi "
            f"dan {info['vs_mm_moe']['delta_auroc']:+.4f} AUROC. "
            "Target akurasi ≥85% bersama AUROC ≥0,90 "
            + ("tercapai." if target85["both_reached"] else "belum tercapai.")
            + " Kurva epoch dan pathway hanya mengukur cabang neural. "
            "Evaluasi ini eksploratif karena cohort yang sama dipakai berulang selama pengembangan."
        )
        comp = pd.DataFrame(info["components"])
        replay = info["hybrid_v1_replay"]["pact_gbm"]
        evidence = (
            f"Seluruh {replay['predictions']} prediksi Hybrid awal cocok dengan arsip per pasien dan seed."
            if replay["status"] == "verified"
            else "Prediksi Hybrid awal dihitung ulang tanpa arsip pembanding."
        )
        comparison = (
            "## Perbandingan pada pasien yang sama\n\n"
            "Kolom corrected dan newly_wrong menunjukkan kesalahan yang diperbaiki dan ditambahkan oleh "
            "stacking dibanding setiap baris. Classical_only dilatih ulang tanpa skor neural. "
            f"Hybrid_v1 memakai kembali aturan bobot versi awal. {evidence}\n\n"
            + comp[
                [
                    "component",
                    "correct",
                    "accuracy",
                    "auroc",
                    "sensitivity",
                    "specificity",
                    "corrected",
                    "newly_wrong",
                ]
            ].to_markdown(index=False, floatfmt=".4f")
            + "\n\n## Confusion matrix\n\n"
        )
    with atomic_path(base / "report.md") as tmp:
        tmp.write_text(
            f"# {title} · Evaluasi internal\n\n"
            f"Profil {profile}. Seed {e.split_seeds}. Epoch {cfg.training.max_epochs}. "
            f"Prediksi benar {correct}/{len(pact)} ({result['accuracy']:.2%}). AUROC {result['auroc']:.4f}.\n\n"
            f"Interval Wilson 95% untuk akurasi {low:.2%}–{high:.2%}. "
            f"Akurasi per seed {summary['seed_accuracy_min']:.2%}–{summary['seed_accuracy_max']:.2%}. "
            "Interval ini bersifat deskriptif dan tidak mencakup ketidakpastian akibat pelatihan ulang.\n\n"
            "Setiap pasien dihitung sekali. ROC memakai rerata probabilitas OOF. Keputusan kelas memakai "
            f"{rule}\n\n"
            "Kurva epoch menunjukkan rerata dan simpangan baku antar-fit inner. Akurasi kurva memakai "
            "ambang 0,5. Loss adalah entropi silang MRI. Angka ini tidak mengukur kinerja uji eksternal.\n\n"
            "Perbedaan AUROC positif berarti PACT lebih tinggi. Korelasi pathway dihitung hanya dengan "
            "RNA terukur pasien uji berpasangan. Estimasi yang tidak didukung dibiarkan kosong.\n\n"
            "Tabel rna_availability memisahkan pasien berdasarkan keberadaan RNA setelah inferensi MRI. "
            "AUROC subkelompok satu kelas tidak terdefinisi.\n\n"
            + comparison
            + matrices.to_markdown(index=False, floatfmt=".4f")
            + "\n",
            encoding="utf-8",
        )
    write_json(base / "summary.json", result)
    return result
