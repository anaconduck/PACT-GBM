"""Figures from the current run's aligned out-of-fold probabilities and training records."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from pact_gbm.utils.io import atomic_path


def save(fig, folder, name):
    with atomic_path(folder / f"{name}.pdf") as tmp:
        fig.savefig(tmp, format="pdf", bbox_inches="tight")
    fig.clear()


def render(base, frames, history, paths):
    folder = base / "figures"
    fig = Figure(figsize=(10, 4), layout="constrained")
    roc, pr = fig.subplots(1, 2)
    colors = ["#00786e", "#344869", "#bd5900", "#7056ae", "#ac3a60"]
    for (method, frame), color in zip(frames.items(), colors):
        fpr, tpr, _ = roc_curve(frame.y, frame.p)
        precision, recall, _ = precision_recall_curve(frame.y, frame.p)
        roc.plot(fpr, tpr, label=method, color=color)
        pr.step(recall, precision, where="post", color=color)
    roc.plot([0, 1], [0, 1], "--", color="grey")
    pr.axhline(frames["pact"].y.mean(), linestyle="--", color="grey")
    roc.legend(frameon=False, fontsize=8)
    roc.set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC")
    pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    fig.suptitle("Internal evaluation · mean out-of-fold probability per patient")
    save(fig, folder, "roc_pr")

    fig = Figure(figsize=(3.1 * len(frames), 3.6), layout="constrained")
    axes = fig.subplots(1, len(frames), squeeze=False)[0]
    for ax, (method, frame) in zip(axes, frames.items(), strict=True):
        cm = confusion_matrix(frame.y, frame.decision, labels=[0, 1])
        rates = cm / cm.sum(1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(2, 2):
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n{rates[i, j]:.1%}",
                ha="center",
                va="center",
                color="white" if rates[i, j] > 0.55 else "#162743",
            )
        ax.set(title=method, xlabel="Predicted", ylabel="Observed")
        for tick in (ax.set_xticks, ax.set_yticks):
            tick([0, 1], ["Non-GBM", "GBM"])
    fig.suptitle("Patient counts and row percentages · threshold 0.5")
    save(fig, folder, "confusion")

    losses = pd.DataFrame(history)
    fig = Figure(figsize=(10, 4), layout="constrained")
    train, aux = fig.subplots(1, 2)

    def mean_trajectory(method, field):
        # A converged fit keeps its final objective for the remaining iterations.
        group = losses[losses.model == method]
        if {"seed", "fold"}.issubset(group.columns):
            return group.pivot(index="epoch", columns=["seed", "fold"], values=field).ffill().mean(axis=1)
        return group.groupby("epoch")[field].mean()

    for method, color in zip(frames, colors):
        group = mean_trajectory(method, "classification")
        train.plot(group.index, group, label=method, color=color)
    for field in ("ranking", "total"):
        values = mean_trajectory("pact", field)
        aux.plot(values.index, values, label=field)
    for ax, title in [(train, "Classification"), (aux, "PACT components and total")]:
        ax.set(xlabel="L-BFGS iteration", ylabel="Mean training loss", title=title)
        ax.legend(frameon=False, fontsize=8)
    save(fig, folder, "training_loss")

    table = pd.DataFrame(paths).pivot(index="pathway", columns=["seed", "fold"], values="weight")
    fig = Figure(figsize=(10, max(4, len(table) * 0.22)), layout="constrained")
    ax = fig.subplots()
    mat = ax.imshow(
        table.to_numpy(), aspect="auto", vmin=0, vmax=max(0.01, table.max().max()), cmap="viridis"
    )
    ax.set_xticks(range(len(table.columns)), [f"{s}/{f}" for s, f in table.columns], rotation=90, fontsize=8)
    ax.set_yticks(range(len(table)), [name.removeprefix("HALLMARK_") for name in table.index], fontsize=8)
    ax.set(xlabel="Seed / outer fold", title="PACT · training pathway reliability")
    fig.colorbar(mat, ax=ax, label="Normalized weight")
    save(fig, folder, "pathways")
