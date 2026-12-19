"""Exploratory, patient-aligned PACT diagnostics. No model selection."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import log_loss, roc_auc_score
from pact_gbm.data.research_audit import csv
from pact_gbm.exceptions import DataError
from pact_gbm.utils.io import read_json, atomic_path
from .figures import save
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.evaluation.internal import paired_changes
from pact_gbm.evaluation.manuscript import bootstrap
from .journal import ABLATE
from .model import STRENGTH, ABLATION_STRENGTHS

LABELS = {k: v[0] for k, v in ABLATE.items()}
LABELS.update(
    prototype="Uniform ranking on measured pairs",
    no_pilot="PACT without difficulty weights",
    no_pilot_mri="MRI without difficulty weights",
)
for name, strength in ABLATION_STRENGTHS.items():
    LABELS[name] = f"{'Uniform ranking' if name.startswith('flat') else 'PACT'} · λ={strength:g}"


STAGES = [
    ("deep_only", "Frozen ResNet18", 896),
    ("add_spatial", "+ contrast and spatial descriptors", 1280),
    ("add_focal", "+ focal descriptors", 1700),
    ("no_pilot_mri", "+ local context", 1997),
    ("primary_only", "+ MRI difficulty weights", 1997),
    ("prototype", f"+ uniform ranking λ={STRENGTH:g}", 1997),
    ("pact", f"Full PACT · RNA OT λ={STRENGTH:g}", 1997),
]


def grouped_accuracy(table):
    rows = []
    for (n, correct), group in table.groupby(["n", "correct"], sort=True):
        rows.append(
            dict(
                correct=int(correct),
                n=int(n),
                accuracy=correct / n,
                stages=" / ".join(f"A{r.step} {r.component}" for r in group.itertuples()),
                min_auroc=group.auroc.min(),
                max_auroc=group.auroc.max(),
            )
        )
    return pd.DataFrame(rows)


RNA_STAGES = [
    ("primary_only", "MRI control", 1997),
    ("prototype", "Uniform ranking", 1997),
    ("raw_full_uniform", "Full OT on standardized RNA", 1997),
    ("residual_full_uniform", "+ class residuals", 1997),
    ("full_ot", "+ reliability weights", 1997),
    ("pact", "Full PACT · partial mass", 1997),
]


def ranked(table, folder):
    # Do not attach consecutive-stage deltas to the reordered display.
    cols = [
        "step",
        "component",
        "correct",
        "n",
        "accuracy",
        "auroc",
        "auprc",
        "sensitivity",
        "specificity",
        "brier",
        "log_loss",
    ]
    t = table[cols].sort_values(["correct", "step"], kind="stable").reset_index(drop=True)
    csv(folder / "accuracy_order.csv", t)
    fig = Figure(figsize=(10, 5), layout="constrained")
    ax = fig.subplots()
    for j, r in enumerate(t.itertuples()):
        ax.barh(j, r.accuracy, color="#04645c" if r.step == 7 else "#45678a")
        ax.text(r.accuracy + 0.008, j, f"{r.accuracy:.2%}  ({r.correct}/{r.n})", va="center", fontsize=9)
    ax.set_yticks(range(len(t)), [f"A{r.step}  {r.component}" for r in t.itertuples()])
    ax.invert_yaxis()
    ax.set(
        xlim=(0, 1.21),
        xticks=np.arange(0, 1.01, 0.2),
        xlabel="OOF accuracy",
        title="Ascending accuracy · A numbers indicate original stage order",
    )
    save(fig, folder, "accuracy_order")
    return t


def progressive(frames, folder, stages=STAGES, filename="progressive"):
    rows = []
    previous = None
    for step, (key, label, width) in enumerate(stages, 1):
        f = frames[key].sort_index()
        y, p = f.y.to_numpy(), f.p.to_numpy()
        m = classification_metrics(y, p)
        row = dict(
            step=step,
            model=key,
            component=label,
            width=width,
            n=len(y),
            correct=m["tp"] + m["tn"],
            **{
                k: m[k]
                for k in ("accuracy", "auroc", "auprc", "sensitivity", "specificity", "brier", "log_loss")
            },
        )
        if previous is not None:
            change = paired_changes(f, previous)
            draws = bootstrap(y, p, 2000) - bootstrap(y, previous.p.to_numpy(), 2000)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            row.update(
                delta_auroc=m["auroc"] - rows[-1]["auroc"],
                lo=lo,
                hi=hi,
                **{k: change[k] for k in ("corrected", "newly_wrong", "delta_accuracy_pp")},
            )
        rows.append(row)
        previous = f
    t = pd.DataFrame(rows)
    csv(folder / f"{filename}.csv", t)
    fig = Figure(figsize=(12, 5), layout="constrained")
    ax, b = fig.subplots(1, 2)
    ax.plot(t.step, t.accuracy, "o-", label="Accuracy")
    ax.plot(t.step, t.auroc, "s-", label="AUROC")
    ax.set(ylim=(0, 1), xticks=t.step, xlabel="Stage", ylabel="OOF score")
    ax.legend()
    b.axvline(0, color="grey", ls="--")
    for r in rows[1:]:
        b.plot([r["lo"], r["hi"]], [r["step"]] * 2, color="#296b83")
        b.scatter(r["delta_auroc"], r["step"], color="#152f57")
    b.set_yticks(t.step.iloc[1:], t.component.iloc[1:], fontsize=8)
    b.invert_yaxis()
    b.set_xlabel("AUROC change from previous stage · paired 95% CI")
    fig.suptitle("Cumulative development · fixed order · exploratory")
    save(fig, folder, filename)
    print(
        t[["step", "component", "correct", "accuracy", "auroc", "delta_accuracy_pp"]].to_string(index=False)
    )
    return t


def diagnostics(frames, folds):
    ref = frames["pact"]
    y = ref.y.to_numpy()
    p = ref.p.to_numpy()
    rng = np.random.default_rng(17)
    draws = np.column_stack(
        [rng.choice(ix, (2000, len(ix))) for c in (0, 1) if len(ix := np.flatnonzero(y == c))]
    )
    rows = []
    for key, label in LABELS.items():
        if key not in frames:
            continue
        f = frames[key]
        if not f.index.is_unique or set(f.index) != set(ref.index) or not f.loc[ref.index].y.equals(ref.y):
            raise DataError("Unaligned ablation patients")
        q = f.loc[ref.index].p.to_numpy()
        delta = (q - y) ** 2 - (p - y) ** 2
        lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
        tv = []
        active = []
        for info in folds:
            a, b = info["pact"], info[key]
            active.append(b["active"])
            if not (a["active"] and b["active"]):
                continue
            for side in ("positive", "negative"):
                if not np.array_equal(a[side], b[side]):
                    raise DataError("Transport patients differ")
            u, v = np.asarray(a["plan"]), np.asarray(b["plan"])
            tv.append(0.5 * np.abs(u / u.sum() - v / v.sum()).sum())
        rows.append(
            dict(
                model=key,
                method=label,
                n=len(y),
                accuracy=((q >= 0.5) == y).mean(),
                auroc=roc_auc_score(y, q),
                brier=np.mean((q - y) ** 2),
                log_loss=log_loss(y, q),
                brier_variant_minus_full=delta.mean(),
                lo=lo,
                hi=hi,
                mean_abs_probability_change=np.abs(q - p).mean(),
                changed_decisions=int(((q >= 0.5) != (p >= 0.5)).sum()),
                active_folds=sum(active),
                comparable_plans=len(tv),
                mean_plan_tv=np.mean(tv) if tv else None,
            )
        )
    return pd.DataFrame(rows)


def report_ablation(folder, frames, plan, base):
    folds = []
    for fold in plan["folds"]:
        name = f"{fold['seed']}_{fold['fold']}"
        body = read_json(base / "folds" / name / "complete.json")["body"]
        if body["test"] != fold["test"]:
            raise DataError("Ablation fold mismatch")
        folds.append(body["info"])
    t = diagnostics(frames, folds)
    csv(folder / "ablation_diagnostics.csv", t)
    plot = t[t.model != "pact"]
    fig = Figure(figsize=(12, 8), layout="constrained")
    ax, b = fig.subplots(1, 2)
    for j, row in enumerate(plot.itertuples()):
        ax.plot([row.lo, row.hi], [j, j], color="#296b83")
        ax.scatter(row.brier_variant_minus_full, j, color="#152f57")
    ax.axvline(0, color="grey", ls="--")
    ax.set_yticks(range(len(plot)), plot.method)
    ax.set_xlabel("Brier score difference · positive favors Full PACT\nPaired bootstrap 95% CI")
    b.barh(range(len(plot)), plot.mean_abs_probability_change * 100, color="#24695e")
    b.set(yticks=[], xlabel="Mean absolute probability shift (percentage points)")
    fig.suptitle("Patient-level OOF sensitivity · exploratory")
    save(fig, folder, "ablation_diagnostics")
    if set(ABLATION_STRENGTHS) <= set(frames):
        data = t.set_index("model")
        comparisons = []
        for strength, left, right in [
            (STRENGTH, "pact", "prototype"),
            (1.0, "ot_1", "flat_1"),
            (0.25, "ot_025", "flat_025"),
        ]:
            for metric in ("accuracy", "auroc", "brier", "log_loss"):
                u, v = data.loc[left, metric], data.loc[right, metric]
                comparisons.append(
                    dict(strength=strength, metric=metric, ot=u, uniform=v, ot_minus_uniform=u - v)
                )
        csv(folder / "ranking_strength.csv", comparisons)
        with atomic_path(folder / "ablation.xlsx") as path:
            with path.open("wb") as stream, pd.ExcelWriter(stream, engine="openpyxl") as writer:
                if "deep_only" in frames:
                    stages = progressive(frames, folder)
                    ranked(stages, folder).to_excel(writer, sheet_name="Accuracy_order", index=False)
                    grouped_accuracy(stages).to_excel(writer, sheet_name="Accuracy_summary", index=False)
                    stages.to_excel(writer, sheet_name="T05_progressive", index=False)
                if "raw_full_uniform" in frames:
                    progressive(frames, folder, RNA_STAGES, "rna_steps").to_excel(
                        writer, sheet_name="RNA_steps", index=False
                    )
                t.to_excel(writer, sheet_name="T05_extended", index=False)
                pd.DataFrame(comparisons).to_excel(writer, sheet_name="S_ranking_strength", index=False)
                for sheet in writer.sheets.values():
                    sheet.freeze_panes = "C2"
                    for col in sheet.columns:
                        sheet.column_dimensions[col[0].column_letter].width = max(15, len(col[0].value) + 3)
                    sheet.column_dimensions["B"].width = 40
                    if sheet.title == "Accuracy_summary":
                        sheet.column_dimensions["D"].width = 90
                        for cell in sheet["C"][1:]:
                            cell.number_format = "0.00%"
                    if sheet.title == "Accuracy_order":
                        sheet.column_dimensions["B"].width = 48
                        for cell in sheet["E"][1:]:
                            cell.number_format = "0.00%"
                    if sheet.title in ("T05_progressive", "RNA_steps"):
                        sheet.column_dimensions["C"].width = 52
    return t
