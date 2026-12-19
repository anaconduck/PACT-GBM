"""Dedicated MRI-only comparison for routing experiments."""

import pandas as pd
from matplotlib.figure import Figure
from pact_gbm.data.research_audit import csv
from pact_gbm.utils.io import read_json, atomic_path
from .publication import comparisons, curves
from .diagnostics import confusion_panel
from .figures import save
from .routing import ROUTES
from .blend import BLENDS


def routing_report(base, plan, results, frames):
    out = base / "routing"
    names = ("primary_only", "pact", "moe", *ROUTES, *BLENDS)
    selected = {k: frames[k] for k in names}
    mixtures = []
    pathways = []
    rows = []
    history = []
    for f in plan["folds"]:
        folder = base / "folds" / f"{f['seed']}_{f['fold']}"
        info = read_json(folder / "complete.json")["body"]["info"]
        for k in BLENDS:
            mixtures.append(
                dict(
                    model=k,
                    seed=f["seed"],
                    fold=f["fold"],
                    expert_weight=info[k]["weight"],
                    status=info[k]["status"],
                )
            )
        for k in ROUTES:
            m = info[k]
            tag = dict(model=k, seed=f["seed"], fold=f["fold"])
            if k == "pact_route":
                pathway_names = read_json(base / "protocol.json")["pathways"]
                for name, w, r, supported in zip(
                    pathway_names, m["weights"], m["r2"], m["supported"], strict=True
                ):
                    pathways.append(dict(**tag, pathway=name, weight=w, inner_r2=r if supported else None))
            rows.append(
                dict(
                    **tag,
                    active=m["active"],
                    coverage=m["coverage"],
                    status=" / ".join(b["status"] for b in m["blocks"]) or "direct",
                )
            )
            history.extend(dict(**tag, **r) for r in m["routing_history"])
    folds = pd.DataFrame(rows)
    performance = pd.DataFrame(
        [
            dict(
                model=k,
                correct=results[k]["tp"] + results[k]["tn"],
                **{
                    field: results[k][field]
                    for field in (
                        "n",
                        "accuracy",
                        "auroc",
                        "auprc",
                        "sensitivity",
                        "specificity",
                        "brier",
                        "log_loss",
                    )
                },
            )
            for k in names
        ]
    )
    stats = comparisons(selected, reference="pact_hybrid")
    tables = dict(
        performance=performance,
        blend=pd.DataFrame(mixtures),
        paired_tests=stats,
        transport=folds,
        pathways=pd.DataFrame(pathways),
    )
    for k, t in tables.items():
        csv(out / (k + ".csv"), t)
    with atomic_path(out / "routing.xlsx") as tmp:
        with tmp.open("wb") as stream, pd.ExcelWriter(stream, engine="openpyxl") as writer:
            for k, t in tables.items():
                t.to_excel(writer, sheet_name=k, index=False)
    csv(out / "history.csv", history)
    curves(out, selected, "MRI inference · PACT routing")
    confusion_panel(out, selected)
    t = pd.DataFrame(history)
    g = t[t.model == "pact_route"].groupby("epoch").mean(numeric_only=True)
    fig = Figure(figsize=(10, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.plot(g.index, g.kl)
    left.set(xlabel="Epoch", ylabel="Mean routing KL")
    for key in ("image_expert_1", "rna_expert_1"):
        right.plot(g.index, g[key], label=key)
    right.set(ylim=(0, 1), xlabel="Epoch", ylabel="Mean gate probability")
    right.legend()
    save(fig, out, "expert_usage")
    count = int(folds[folds.model == "pact_route"].active.sum())
    print(f"PACT routing active {count}/{len(plan['folds'])} | {out / 'routing.xlsx'}")
    return dict(active_folds=count, reference="pact_hybrid", control="pact")
