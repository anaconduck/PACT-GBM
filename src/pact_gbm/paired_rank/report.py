"""Descriptive, paired evidence. Archived predictions enter only after fitting."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_curve, roc_auc_score

from pact_gbm.data.research_audit import csv
from pact_gbm.evaluation.internal import accuracy_summary, joint_targets, paired_changes, pairing_summary
from pact_gbm.evaluation.manuscript import align, summary, verify
from pact_gbm.evaluation.plots import plt, save_figure
from pact_gbm.evaluation.stacked import protocol as stack_protocol
from pact_gbm.evaluation.statistics import holm
from pact_gbm.exceptions import DataError
from pact_gbm.paired_rank.model import MAIN, VARIANTS
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import atomic_path, read_json, write_json

HISTORY = {
    "pact_gbm": {
        "neural": "pact_spatial",
        "logistic": "logistic",
        "trees": "extra_trees",
        "classical_only": "classical_only",
        "hybrid_v1": "pact_hybrid",
        "predicted_probability": "pact_stacked",
    },
    "adapted_mm_moe": {
        "neural": "mm_moe_spatial",
        "hybrid_v1": "mm_moe_hybrid",
        "predicted_probability": "mm_moe_stacked",
    },
}


def historical(study, frames):
    """Read the exact, matched archive, never choose between prior experiments."""
    cfg = study.cfg
    digest = stack_protocol(study)
    scope = "one_seed_core" if len(cfg.experiments.split_seeds) == 1 else "full_core"
    prior = cfg.path("results/internal_stacked") / scope / f"budget_{cfg.experiments.budget}" / digest[:16]
    if not (prior / "summary.json").exists():
        return dict(status="unavailable", path=str(prior))
    meta = read_json(prior / "summary.json")
    if (
        meta["stack_protocol"] != digest
        or meta["protocol"] != study.fingerprint
        or meta["split_hash"] != study.plan["hash"]
        or meta["seeds"] != cfg.experiments.split_seeds
    ):
        raise DataError("Stacking archive is incompatible")
    source = pd.read_csv(prior / "tables/table2_classification_internal.csv").set_index("model")
    hashes = {}
    expected = {(f["seed"], f["fold"], i) for f in study.plan["folds"] for i in f["test"]}
    for model, cols in HISTORY.items():
        path = prior / "oof" / f"{model}.csv"
        hashes[model] = file_hash(path)
        raw = pd.read_csv(path, float_precision="round_trip")
        if (
            source.loc[model, "source_sha256"] != hashes[model]
            or set(raw.stack_protocol) != {digest}
            or set(raw.split_hash) != {study.plan["hash"]}
            or set(raw.model) != {model}
            or set(zip(raw.seed, raw.fold, raw.patient_id)) != expected
            or not (raw.threshold == 0.5).all()
        ):
            raise DataError("Stacking archive failed verification")
        for col, name in cols.items():
            p = raw[col]
            if not p.between(0, 1).all():
                raise DataError("Invalid historical prediction")
            data = raw.assign(predicted_probability=p, predicted_label=(p >= 0.5).astype(int))
            frame = align(data, study.plan["ids"], cfg.experiments.split_seeds, soft_vote=True)
            if not frame.index.equals(frames[MAIN].index) or not np.array_equal(frame.y, frames[MAIN].y):
                raise DataError("Historical outcomes disagree")
            frames[name] = frame
    return dict(status="matched", path=str(prior), hashes=hashes)


def comparison(frames, resamples):
    current = frames[MAIN]
    ref, dist = summary(current, resamples)
    rows = []
    for name, frame in frames.items():
        changes = paired_changes(current, frame)
        metrics, sample = summary(frame.loc[current.index], resamples)
        verify(frame, metrics)
        discordant = changes["corrected"] + changes["newly_wrong"]
        p = binomtest(changes["corrected"], discordant, 0.5).pvalue if discordant else 1.0
        lo, hi = np.quantile(dist - sample, [0.025, 0.975])
        rows.append(
            dict(
                model=name,
                correct=changes["previous_correct"],
                **metrics,
                corrected=changes["corrected"],
                newly_wrong=changes["newly_wrong"],
                delta_accuracy_pp=changes["delta_accuracy_pp"],
                delta_auroc=ref["auroc"] - metrics["auroc"],
                delta_auroc_low=lo,
                delta_auroc_high=hi,
                mcnemar_p=p if name != MAIN else None,
            )
        )
    # Fixed family, including archived comparators even if unavailable.
    family = len(VARIANTS) - 1 + sum(len(item) for item in HISTORY.values())
    controls = [r for r in rows if r["model"] != MAIN]
    for row, q in zip(controls, holm([r["mcnemar_p"] for r in controls], family), strict=True):
        row["holm_p"] = q
    return pd.DataFrame(rows)


def plots(base, frames, table, info):
    dest = base / "figures"
    colors = ["#00786d", "#45347a", "#bf6b28", "#788c24", "#ae4276", "#577497"]
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    data = []
    for name, color in zip([MAIN, "mri_only", "shuffle", "pact_stacked", "logistic", "extra_trees"], colors):
        if name not in frames:
            continue
        f = frames[name]
        fp, tp, _ = roc_curve(f.y, f.p, drop_intermediate=False)
        ax.plot(
            fp,
            tp,
            color=color,
            lw=2.5 if name == MAIN else 1.25,
            label=f"{name}  {table.loc[name, 'auroc']:.3f}",
        )
        data.append(pd.DataFrame(dict(model=name, fpr=fp, tpr=tp)))
    ax.plot([0, 1], [0, 1], ":", color=".55")
    ax.set(
        xlabel="False positive rate", ylabel="True positive rate", title="Internal OOF · patient-level ROC"
    )
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, dest / "roc", pd.concat(data), info)
    row = table.loc[MAIN]
    matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0)
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            str(v),
            ha="center",
            va="center",
            fontsize=16,
            color="white" if v > matrix.max() / 2 else "black",
        )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Non-GBM", "GBM"],
        yticklabels=["Non-GBM", "GBM"],
        xlabel="Predicted",
        ylabel="Observed",
        title="PACT rank · OOF · threshold 0.5",
    )
    save_figure(fig, dest / "confusion_matrix", pd.DataFrame(matrix), info)
    sub = table.loc[list(VARIANTS[1:])].sort_values("delta_auroc")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.axvline(0, color=".6", ls=":")
    positions = np.arange(len(sub))
    ax.hlines(positions, sub.delta_auroc_low, sub.delta_auroc_high, color=colors[1])
    ax.scatter(sub.delta_auroc, positions, color=colors[0])
    ax.set_yticks(positions, labels=sub.index)
    ax.set(xlabel="AUROC difference (PACT rank minus control)", title="Paired bootstrap · 95% intervals")
    save_figure(fig, dest / "ablation", sub.reset_index(), info)
    history = pd.read_csv(base / "tables/inner_history.csv")
    curves = history.groupby(["iteration", "phase"], as_index=False).agg(
        fits=("loss", "size"), accuracy=("accuracy", "mean"), loss=("loss", "mean"), auroc=("auroc", "mean")
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric in zip(axes, ["accuracy", "loss", "auroc"], strict=True):
        for phase, block in curves.groupby("phase"):
            ax.plot(block.iteration, block[metric], label=phase)
        ax.set(xlabel="L-BFGS iteration", ylabel=metric, title="Inner folds · active fits only")
        ax.legend(frameon=False)
    save_figure(fig, dest / "learning_curves", curves, info)
    pathways = pd.read_csv(base / "tables/all_50_pathways.csv").sort_values("weight")
    fig, ax = plt.subplots(figsize=(9, 11), layout="constrained")
    ax.barh(pathways.pathway.str.replace("HALLMARK_", "", regex=False), pathways.weight, color=colors[0])
    ax.set(xlabel="Mean training weight", title="Hallmark · pairing weights across refits")
    ax.tick_params(axis="y", labelsize=7)
    save_figure(fig, dest / "pathways", pathways, info)


def standing(table, complete):
    if not complete:
        return {"accuracy": "arsip tidak lengkap", "auroc": "arsip tidak lengkap"}

    def classify(field):
        value = table.loc[MAIN, field]
        best = table.drop(index=MAIN)[field].max()
        if np.isclose(value, best, rtol=0, atol=1e-12):
            return "seri di posisi teratas"
        return "tertinggi" if value > best else "di bawah pembanding terbaik"

    return {"accuracy": classify("correct"), "auroc": classify("auroc")}


def report(study, base, frames, raw, fingerprint, refits):
    e = study.cfg.experiments
    out = base / "tables"
    history = historical(study, frames)
    table = comparison(frames, e.bootstrap_resamples)
    csv(out / "comparison.csv", table)
    csv(out / "rna_availability.csv", pairing_summary(study, frames))
    csv(out / "patient_internal.csv", pd.concat([d.reset_index().assign(model=m) for m, d in frames.items()]))
    perseed = []
    for (model, seed), g in raw.groupby(["model", "seed"]):
        perseed.append(
            dict(
                model=model,
                seed=seed,
                accuracy=(g.predicted_label == g.true_label).mean(),
                auroc=roc_auc_score(g.true_label, g.predicted_probability),
            )
        )
    csv(out / "per_seed.csv", perseed)
    table = table.set_index("model")
    row = table.loc[MAIN]
    result = accuracy_summary(
        frames[MAIN], [r["accuracy"] for r in perseed if r["model"] == MAIN], targets=(85, 86, 87)
    )
    joint_targets(result, row.auroc)
    csv(out / "targets.csv", result["targets"])

    def difference(name):
        if name not in table.index:
            return None
        other = table.loc[name]
        return dict(
            net_correct=int(row.correct - other.correct),
            delta_auroc=other.delta_auroc,
            corrected=int(other.corrected),
            newly_wrong=int(other.newly_wrong),
        )

    others = table.drop(index=MAIN)
    complete = history["status"] == "matched"
    result.update(
        profile="internal_paired_rank",
        model=MAIN,
        protocol=fingerprint,
        split_hash=study.plan["hash"],
        seeds=e.split_seeds,
        results=str(base),
        archive=history,
        auroc=row.auroc,
        sensitivity=row.sensitivity,
        specificity=row.specificity,
        auroc_ci=[row.ci_low, row.ci_high],
        active_refits=sum(r["status"] == "optimal" for r in refits),
        total_refits=len(refits),
        vs_stacked=difference("pact_stacked"),
        vs_mri_only=difference("mri_only"),
        vs_shuffle=difference("shuffle"),
        vs_logistic=difference("logistic"),
        vs_extra_trees=difference("extra_trees"),
        standing=standing(table, complete),
        beats_all_accuracy=bool(row.correct > others.correct.max()) if complete else None,
        beats_all_auroc=bool(row.auroc > others.auroc.max() + 1e-12) if complete else None,
    )
    plots(base, frames, table, result)
    with atomic_path(base / "internal.xlsx") as path:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name in (
                "comparison",
                "per_seed",
                "targets",
                "selection",
                "inner_history",
                "transport",
                "rna_availability",
                "all_50_pathways",
                "pathway_by_fold",
            ):
                pd.read_csv(out / f"{name}.csv").to_excel(writer, sheet_name=name, index=False)
    with atomic_path(base / "report.md") as path:
        path.write_text(
            "# PACT-GBM · Peringkat pasangan MRI\n\n"
            f"Prediksi benar {result['correct']}/{result['patients']} ({row.accuracy:.2%}). AUROC {row.auroc:.4f} "
            f"(interval bootstrap 95% {row.ci_low:.4f}–{row.ci_high:.4f}). "
            f"Transport aktif pada {result['active_refits']}/{len(refits)} refit. "
            f"Status arsip stacking {history['status']}.\n\n"
            f"Akurasi {result['standing']['accuracy']}. AUROC {result['standing']['auroc']}. "
            f"Target bersama akurasi ≥85% dan AUROC ≥0,90 {'tercapai' if result['targets'][0]['both_reached'] else 'belum tercapai'}.\n\n"
            "Setiap pasien dihitung sekali setelah perataan probabilitas antarseed. "
            "Akurasi memakai ambang 0,5. Kolom corrected dan newly_wrong menunjukkan kesalahan yang "
            "diperbaiki dan ditambahkan metode utama dibanding baris terkait. "
            "Nilai Holm mengoreksi uji McNemar dua sisi untuk 15 pembanding. "
            "Interval bersyarat pada prediksi tersimpan. Cohort ini telah digunakan berulang selama pengembangan. "
            "Perbandingan eksploratif ini belum menguji generalisasi eksternal.\n\n"
            + table[
                [
                    "correct",
                    "accuracy",
                    "auroc",
                    "sensitivity",
                    "specificity",
                    "corrected",
                    "newly_wrong",
                    "holm_p",
                ]
            ].to_markdown(floatfmt=".4f")
            + "\n\nModel MRI memakai optimasi konveks. Kurva epoch pada hasil Spatial hanya berlaku untuk model lama. "
            "Kurva iterasi hanya memuat fit inner yang masih berjalan dan memakai loss klasifikasi tanpa penalti. "
            "Bobot Hallmark adalah bobot pencocokan saat pelatihan. "
            "Lihat hasil per status RNA untuk menilai ketimpangan kelompok.\n",
            encoding="utf-8",
        )
    write_json(base / "summary.json", result)
    return result
