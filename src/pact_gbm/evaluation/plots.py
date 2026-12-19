from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from pact_gbm.utils.io import write_json


def save_figure(fig, base: Path, data: pd.DataFrame, provenance: dict) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for extension in ["svg", "pdf", "png"]:
        fig.savefig(base.with_suffix("."+extension), dpi=300, bbox_inches="tight")
    data.to_csv(base.with_suffix(".csv"), index=False)
    write_json(base.with_suffix(".json"), provenance)
    plt.close(fig)


def prediction_plots(frame: pd.DataFrame, destination: Path, provenance: dict) -> None:
    if frame.empty:
        return
    fig_roc, ax_roc = plt.subplots()
    fig_pr, ax_pr = plt.subplots()
    fig_cal, ax_cal = plt.subplots()
    for method, group in frame.groupby("method"):
        y, p = group.label.to_numpy(), group.probability.to_numpy()
        if len(set(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        ci = provenance.get("confidence_intervals", {})
        roc_ci, pr_ci = ci.get("auroc", {}).get(method), ci.get("auprc", {}).get(method)
        roc_label = f"{method}: AUC={roc_auc_score(y, p):.3f}" + (f" [{roc_ci[0]:.3f}, {roc_ci[1]:.3f}]" if roc_ci else "")
        pr_label = f"{method}: AP={average_precision_score(y, p):.3f}" + (f" [{pr_ci[0]:.3f}, {pr_ci[1]:.3f}]" if pr_ci else "")
        ax_roc.plot(fpr, tpr, label=roc_label)
        ax_pr.plot(recall, precision, label=pr_label)
        observed, predicted = calibration_curve(y, p, n_bins=10, strategy="uniform")
        ax_cal.plot(predicted, observed, marker="o", label=method)
    for ax, xlabel, ylabel in [(ax_roc, "False positive rate", "True positive rate"),
                              (ax_pr, "Recall", "Precision"), (ax_cal, "Mean predicted probability", "Observed fraction GBM")]:
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.legend(fontsize=7)
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=.3)
    ax_cal.plot([0, 1], [0, 1], "k--", alpha=.3)
    for fig, name in [(fig_roc, "roc"), (fig_pr, "precision_recall"), (fig_cal, "calibration")]:
        save_figure(fig, destination/name, frame, provenance)
    if "pact_gbm" in set(frame.method):
        group = frame[frame.method == "pact_gbm"]
        matrix = confusion_matrix(group.label, group.probability >= .5, labels=[0, 1])
        fig, ax = plt.subplots()
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Observed")
        save_figure(fig, destination/"confusion_matrix", group, provenance)


def forest_plot(differences: pd.DataFrame, destination: Path, provenance: dict) -> None:
    if differences.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(3, len(differences)*.45)))
    for i, row in differences.reset_index(drop=True).iterrows():
        ax.plot([row.ci_low, row.ci_high], [i, i], color="black")
        ax.plot(row.delta_auroc, i, "o")
    ax.axvline(0, color="gray", linestyle="--")
    ax.set(yticks=np.arange(len(differences)), yticklabels=differences.comparator,
           xlabel="PACT minus comparator AUROC (paired patient bootstrap 95% CI)")
    save_figure(fig, destination, differences, provenance)


def anchor_plot(frame: pd.DataFrame, destination: Path, provenance: dict) -> None:
    fig, ax = plt.subplots()
    for method, group in frame.groupby("method"):
        values = group.groupby("anchor_fraction")["auroc"].mean().sort_index()
        ax.plot(values.index, values.values, marker="o", label=method)
    ax.set(xlabel="Exposed anchor fraction", ylabel="AUROC")
    ax.legend()
    save_figure(fig, destination, frame, provenance)


def fidelity_plot(frame: pd.DataFrame, destination: Path, provenance: dict) -> None:
    valid = frame[frame["mse_ratio"].notna()]
    if valid.empty:
        return
    fig, ax = plt.subplots()
    ax.scatter(valid.weight, valid.mse_ratio)
    ax.axhline(1, color="gray", linestyle="--")
    ax.set(xlabel="Training OOF reliability weight", ylabel="Held-out residual MSE / zero-baseline MSE")
    save_figure(fig, destination, frame, provenance)
