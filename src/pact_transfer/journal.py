"""Publication panels from complete, patient-aligned outer predictions."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.exceptions import DataError
from .baselines import FUSION, CLASSICAL
from .figures import save
from .substudies import MAIN, PERCENT, SENSITIVITY, SHUFFLES

LABEL = dict(
    primary_only="MRI-only control (adaptive RBF)",
    rank_transfer="Adapted Rank Transfer",
    logistic="MRI-only (logistic)",
    svm_rbf="MRI-only (SVM-RBF)",
    forest="MRI-only (random forest)",
    rna_only="RNA-only",
    ef="Adapted Early Fusion",
    lf="Adapted Late Fusion",
    moe="Adapted MM-MoE",
    paired_kd="Generic Paired KD",
    mkd="Adapted MKD",
    pact="PACT (Ours)",
)
RNA_MODELS = ("rna_only", "rna_svm_rbf", "rna_forest")
ESTIMATORS = ("Logistic regression", "SVM-RBF", "Random forest")
ABLATE = {
    "primary_only": ("PACT w/o RNA", "—", "—", "—", "—"),
    "no_residual": ("PACT w/o Residual", "✗", "✓", "✓", "✓"),
    "uniform": ("PACT w/o Reliability", "✓", "✗", "✓", "✓"),
    "full_ot": ("PACT w/o Partial OT", "✓", "✓", "Full", "✓"),
    "random_coupling": ("PACT w/ Random Pairing", "✓", "✓", "Random", "✓"),
    "shuffle": ("PACT w/ Shuffled RNA", "✓", "✓", "✓", "✓"),
    "independent": ("PACT w/ Independent Coupling", "✓", "✓", "Modified", "✓"),
    "pact": ("Full PACT", "✓", "✓", "✓", "✓"),
}
HALLMARK = (
    "ANGIOGENESIS",
    "HYPOXIA",
    "MYC_TARGETS_V1",
    "MYC_TARGETS_V2",
    "GLYCOLYSIS",
    "E2F_TARGETS",
    "G2M_CHECKPOINT",
    "EPITHELIAL_MESENCHYMAL_TRANSITION",
)


def pooled(df, name, ids, seeds):
    data = df[df.model == name]
    if data.duplicated(["patient_id", "seed"]).any() or set(data.seed) != set(seeds):
        raise DataError(f"Duplicate or missing seed for {name}")
    if any(set(g.patient_id) != set(ids) for _, g in data.groupby("seed")):
        raise DataError(f"Incomplete patient coverage for {name}")
    return data.groupby("patient_id").p.mean().loc[ids].to_numpy()


def panel_metrics(y, p, full=False):
    m = classification_metrics(y, p)
    fields = ["n", "accuracy", "auroc"] + (["auprc"] if full else []) + ["sensitivity", "specificity"]
    row = {k: m[k] for k in fields}
    if not full:
        denom = 2 * m["tp"] + m["fp"] + m["fn"]
        row["f1"] = 2 * m["tp"] / denom if denom else None
    return row


def external_table(results, rows=None):
    external = {r["model"]: r for r in rows or []}
    table = []
    for name in MAIN:
        old = results[name]["auroc"]
        r = external.get(name)
        table.append(
            dict(
                method=LABEL[name],
                internal_auroc=old,
                external_auroc=r["auroc"] if r else None,
                delta_auroc=r["auroc"] - old if r else None,
                external_accuracy=r["accuracy"] if r else None,
                external_auroc_ci95=r["auroc_ci"].tolist() if r else None,
                external_accuracy_ci95=r["accuracy_ci"] if r else None,
                status="evaluated" if r else "not_run",
            )
        )
    return pd.DataFrame(table)


def mark_best(table, group=None):
    for field in ("auroc", "accuracy"):
        top = table.groupby(group)[field].transform("max") if group else table[field].max()
        table["best_" + field] = np.isclose(table[field], top, atol=1e-12, rtol=0)
    return table


def journal(study, frames, paired, extra, missing, bio, results):
    seeds = study.cfg.experiments.split_seeds
    ids = sorted(study.plan["ids"])
    pairs = [k for k in ids if k in study.rna]
    y = study.y(ids)
    yp = study.y(pairs)
    mri = {k: frames[k].loc[pairs].p.to_numpy() for k in MAIN}
    joint = {k: pooled(paired, k, pairs, seeds) for k in (*FUSION, *RNA_MODELS)}
    # Mirror the model families for both modalities and keep all scores visible.
    uni = []
    for method, rna, estimator in zip(CLASSICAL, RNA_MODELS, ESTIMATORS, strict=True):
        for label, model, p in (
            ("MRI-only", method, frames[method].loc[pairs].p.to_numpy()),
            ("RNA-only", rna, joint[rna]),
        ):
            uni.append(dict(method=label, estimator=estimator, model=model, **panel_metrics(yp, p)))
    uni.append(
        dict(
            method="MRI-only",
            estimator="Adaptive RBF control",
            model="primary_only",
            **panel_metrics(yp, mri["primary_only"]),
        )
    )
    unimodal = pd.DataFrame(uni)
    multi = []
    for group, methods, values, access in (("A", FUSION, joint, "MRI + RNA"), ("B", MAIN, mri, "MRI")):
        for method in methods:
            multi.append(
                dict(group=group, method=LABEL[method], inference=access, **panel_metrics(yp, values[method]))
            )
    multi = mark_best(pd.DataFrame(multi), "group")
    full, only = [], []
    for name in MAIN:
        training = "MRI" if name == "primary_only" else "MRI + RNA"
        full.append(
            dict(method=LABEL[name], training=training, **panel_metrics(y, frames[name].loc[ids].p, True))
        )
        scores = pd.Series(pooled(extra, "only_" + name, ids, seeds), index=ids).loc[pairs].to_numpy()
        only.append(
            dict(
                method=LABEL[name],
                training=training,
                **panel_metrics(yp, scores, True),
                all_training_auroc=panel_metrics(yp, mri[name])["auroc"],
            )
        )
    ablation = []
    for k, flags in ABLATE.items():
        ablation.append(
            dict(
                zip(("method", "residual", "reliability", "partial_ot", "ranking"), flags, strict=True),
                accuracy=results[k]["accuracy"],
                auroc=results[k]["auroc"],
                full_minus_variant_auroc=results["pact"]["auroc"] - results[k]["auroc"],
                full_minus_variant_accuracy_pp=100 * (results["pact"]["accuracy"] - results[k]["accuracy"]),
            )
        )
    sensitivity = []
    for pct in PERCENT:
        for name in SENSITIVITY:
            key = f"{name}_{pct}"
            status = missing.get(key)
            m = {}
            if not status:
                if pct == 100:
                    m = results[name]
                elif name == "pact" and pct == 0:
                    m = results["primary_only"]
                    status = "MRI fallback"
                elif name == "pact" and pct != 10:
                    m = results[f"paired_{pct}"]
                else:
                    m = panel_metrics(y, pooled(extra, key, ids, seeds))
            sensitivity.append(
                dict(
                    percent=pct,
                    method=name,
                    status=status or "evaluated",
                    accuracy=m.get("accuracy"),
                    auroc=m.get("auroc"),
                )
            )
    sensitivity = pd.DataFrame(sensitivity)

    def wide(field):
        return sensitivity.pivot(index="percent", columns="method", values=field)[
            list(SENSITIVITY)
        ].reset_index()

    paths = bio.reset_index().rename(
        columns=dict(
            weight="reliability",
            r2="inner_r2",
            outer_oof_r2="oof_r2",
            outer_oof_rho="spearman",
            bh_descriptive="fdr",
        )
    )
    lookup = paths.set_index("pathway")
    selected = lookup.reindex(["HALLMARK_" + k for k in HALLMARK]).reset_index()
    selected = selected[["pathway", "reliability", "matching_gain", "oof_r2", "spearman", "fdr"]]
    permutations = [dict(repeat=0, auroc=results["shuffle"]["auroc"])]
    for j in range(1, SHUFFLES):
        permutations.append(
            dict(repeat=j, auroc=panel_metrics(y, pooled(extra, f"shuffle_{j}", ids, seeds))["auroc"])
        )
    return dict(
        T02_unimodal=unimodal[unimodal.estimator == "Logistic regression"].copy(),
        S_unimodal_paired=mark_best(unimodal, "method"),
        T03_multimodal=multi,
        T04_full=mark_best(pd.DataFrame(full)),
        T05_ablation=mark_best(pd.DataFrame(ablation)),
        T06_pairs=wide("auroc"),
        T07_pathways=selected,
        T08_external=external_table(results),
        S_paired_only=pd.DataFrame(only),
        S_pair_accuracy=wide("accuracy"),
        S_pair_status=sensitivity,
        S_pathways=paths,
        S_shuffle=pd.DataFrame(permutations),
    )


def alignment_plot(folder, meta, names, seed, fold):
    fig = Figure(figsize=(14, 5), layout="constrained")
    diag = meta["transport"]
    cost = np.where(diag["allowed"], diag["cost"], np.nan)
    plan = np.asarray(meta["plan"])
    residual = np.where(meta["observed"], meta["truth"], np.nan)
    a, b, c = fig.subplots(1, 3)
    im = a.imshow(residual, aspect="auto", cmap="RdBu_r")
    a.set(
        title="Cross-fitted RNA residuals", xlabel=f"{len(names)} pathways", ylabel="Paired training patients"
    )
    fig.colorbar(im, ax=a, shrink=0.7)
    for ax, v, title in [(b, cost, "Weighted cost"), (c, plan, "Transported mass")]:
        im = ax.imshow(v, aspect="auto", cmap="magma", vmin=0)
        ax.set(title=title, xlabel="Non-GBM training pairs", ylabel="GBM training pairs")
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle(f"PACT · seed {seed} · fold {fold} · {diag['status']}")
    save(fig, folder, "F08_alignment")


def supplements(folder, tables, seed_rows, frames):
    def panel(width=7, height=4):
        fig = Figure(figsize=(width, height), layout="constrained")
        return fig, fig.subplots()

    fig = Figure(figsize=(10, 4.5), layout="constrained")
    matrix, cal = fig.subplots(1, 2)
    g = frames["pact"]
    cm = confusion_matrix(g.y, g.decision, labels=[0, 1])
    rates = cm / cm.sum(1, keepdims=True)
    matrix.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(2, 2):
        matrix.text(
            j,
            i,
            f"{cm[i, j]}\n{rates[i, j]:.1%}",
            ha="center",
            va="center",
            color="white" if rates[i, j] > 0.55 else "#162743",
        )
    for tick in (matrix.set_xticks, matrix.set_yticks):
        tick([0, 1], ["Non-GBM", "GBM"])
    matrix.set(xlabel="Predicted", ylabel="Observed", title="PACT · threshold 0.5")
    for k in MAIN:
        f = frames[k]
        rate, pred = calibration_curve(f.y, f.p, n_bins=5, strategy="quantile")
        cal.plot(pred, rate, marker=".", label=LABEL[k])
    cal.plot([0, 1], [0, 1], "--", color="grey")
    cal.set(
        xlabel="Mean predicted probability",
        ylabel="Observed frequency",
        title="Calibration · five quantile bins",
    )
    cal.legend(fontsize=7)
    save(fig, folder, "F05_confusion_calibration")
    fig, ax = panel()
    stats = tables["S_statistics"].set_index("model")
    for j, k in enumerate(list(ABLATE)[:-1]):
        row = stats.loc[k]
        ax.plot([row.lo, row.hi], [j, j], color="#207279")
        ax.scatter(row.delta_auc, j, color="#102f56")
    ax.axvline(0, ls="--", color="gray")
    ax.set_yticks(range(len(ABLATE) - 1), [r[0] for r in list(ABLATE.values())[:-1]])
    ax.set(xlabel="Full PACT minus ablation · AUROC difference and paired 95% CI")
    save(fig, folder, "F06_ablation")
    fig, ax = panel()
    table = tables["T06_pairs"]
    for k in SENSITIVITY:
        ax.plot(table.percent, table[k], marker="o", label=LABEL[k])
    ax.set(xlabel="Paired training data available (%)", ylabel="OOF AUROC", xticks=PERCENT)
    ax.legend(fontsize=8)
    save(fig, folder, "F07_pairs")
    fig, ax = panel(9, 4)
    for j, name in enumerate(MAIN):
        g = seed_rows[seed_rows.model == name]
        ax.scatter(j + np.linspace(-0.15, 0.15, len(g)), g.auroc, c=np.arange(len(g)), cmap="viridis")
    ax.set_xticks(range(len(MAIN)), MAIN)
    ax.set(ylabel="OOF AUROC", title="One point per split seed")
    save(fig, folder, "S03_seeds")
    fig, ax = panel()
    m = tables["S_mass"].set_index("model").loc[["mass_25", "mass_50", "pact", "mass_90", "full_ot"]]
    for field in ("accuracy", "auroc"):
        ax.plot([0.25, 0.5, 0.75, 0.9, 1], m[field], marker="o", label=field)
    ax.legend()
    ax.set(xlabel="Transport mass", ylabel="OOF score")
    save(fig, folder, "S04_mass")
    fig, ax = panel()
    ax.hist(tables["S_shuffle"].auroc, bins="auto", color="#236c72")
    ax.axvline(tables["T05_ablation"].iloc[-1].auroc, color="#b04516", label="Measured pairs")
    ax.legend()
    ax.set(xlabel="OOF AUROC after within-class RNA permutation", ylabel="Refits")
    save(fig, folder, "S06_permutations")
    fig, ax = panel()
    r = tables["S_resources"].set_index("model").loc[list(MAIN)]
    ax.barh(r.index, r.fit_seconds, color="#325870")
    ax.set(xlabel="Mean training seconds per outer fit · cached inputs")
    save(fig, folder, "S08_efficiency")
    fig, ax = panel(11, 4)
    ordered = frames["pact"].sort_values(["y", "p"])
    error = np.stack([(frames[k].loc[ordered.index].decision != ordered.y).to_numpy() for k in MAIN])
    ax.imshow(error, aspect="auto", interpolation="nearest", cmap="Reds", vmin=0, vmax=1)
    ax.axvline((ordered.y == 0).sum() - 0.5, color="black", ls="--")
    ax.set_yticks(range(len(MAIN)), MAIN)
    ax.set(xlabel="Patients by class and PACT probability", title="Misclassifications in red · threshold 0.5")
    save(fig, folder, "S09_errors")
