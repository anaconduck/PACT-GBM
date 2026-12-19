"""Figures based on observed patients, training logs and exported predictions."""

import gzip
import zipfile
import shutil
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from sklearn.calibration import calibration_curve
from pact_gbm.evaluation.plots import plt, save_figure
from pact_gbm.training.study import MAIN
from pact_gbm.training.design import directory
from pact_gbm.utils.io import read_json, write_json

LABELS = ["MRI-only", "Adapted MM-MoE", "Paired KD", "PACT-GBM"]
COLORS = ["#0072B2", "#009E73", "#CC79A7", "#D55E00"]


def figures(study, out):
    dest = out.parent / "figures"
    audit = study.cfg.path("reports/audit")
    gate = read_json(audit / "gate.json")
    counts = pd.DataFrame(gate["counts"]).set_index("subset")
    flow = gate["flow"]
    raw = read_json(audit / "rna_inventory.json")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axis("off")

    def box(x, y, text):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=.65", fc="#e8f3fa", ec="#28638b"),
        )

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#33516b"))

    def line(k):
        r = counts.loc[k]
        return f"{r.total}  ({r.gbm} / {r.astro} / {r.oligo})"

    box(0.23, 0.91, f"MRI  {flow['mri_discovered']} patients")
    box(0.77, 0.91, f"RNA  {raw['primary']} primary profiles")
    for x, k, n in [(0.23, "V", flow["mri_discovered"]), (0.77, "G", raw["primary"])]:
        arrow((x, 0.85), (x, 0.67))
        ax.text(x + 0.02, 0.76, f"{n - counts.loc[k, 'total']} excluded", fontsize=9)
        box(x, 0.59, "Eligible " + line(k))
        arrow((x, 0.52), (x + (0.20 if x < 0.5 else -0.20), 0.36))
        arrow((x, 0.52), (x + (-0.07 if x < 0.5 else 0.07), 0.36))
    for x, k, title in [(0.15, "U", "MRI only"), (0.5, "P", "Verified pairs"), (0.85, "R", "RNA only")]:
        box(x, 0.29, title + "\n" + line(k))
    ax.text(
        0.5,
        0.04,
        "Counts in parentheses show GBM / astrocytoma / oligodendroglioma.  UCSF-PDGM "
        + gate["external"]
        + "  n = "
        + str(counts.loc["E", "total"]),
        ha="center",
        fontsize=9,
    )
    save_figure(fig, dest / "figure2_flow", counts.reset_index(), gate)
    for ext in ["png", "pdf"]:
        shutil.copyfile(dest / f"figure2_flow.{ext}", audit / f"cohort_flow.{ext}")
    masks = pd.read_csv(audit / "mri_inventory.csv")
    fig, axes = plt.subplots(3, 4, figsize=(8, 6), layout="constrained")
    sources = []
    for j, (label, title) in enumerate(
        zip(["gbm", "astro", "oligo"], ["GBM", "Astrocytoma", "Oligodendroglioma"])
    ):
        pid = next((i for i in study.plan["ids"] if study.records[i]["subtype"] == label), None)
        if not pid:
            continue
        path = Path(study.records[pid]["prepared_path"])
        images = np.load(path)["images"]
        meta = read_json(path.with_suffix(".json"))
        choices = masks[(masks.patient_id == pid) & (masks.sequence == "mask")].sort_values("member")
        contour = None
        idx = 8
        if len(choices):
            r = choices.iloc[-1]
            if zipfile.is_zipfile(r.path):
                with zipfile.ZipFile(r.path) as z:
                    data = z.read(r.member)
                im = nib.Nifti1Image.from_bytes(
                    gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data
                )
            else:
                im = nib.load(r.path)
            mask = np.asarray(nib.as_closest_canonical(im).dataobj) > 0
            a, b, _ = meta["bbox_low"]
            c, d, _ = meta["bbox_high"]
            stack = mask[a:c, b:d, meta["z_coordinates_voxel"]]
            idx = int(np.argmax(stack.sum((0, 1))))
            contour = zoom(stack[:, :, idx].astype(float), (224 / (c - a), 224 / (d - b)), order=0)
        sources.append(
            dict(patient_id=pid, subtype=label, slice_index=idx, mask=r.member if len(choices) else None)
        )
        for k, seq in enumerate(["T1", "T1ce", "T2", "FLAIR"]):
            ax = axes[j, k]
            ax.imshow(images[idx, k].T, cmap="gray", origin="lower")
            if contour is not None and contour.any():
                ax.contour(contour.T, [0.5], colors=["#E69F00"], linewidths=0.65)
            ax.set(xticks=[], yticks=[])
            if not j:
                ax.set_title(seq)
            if not k:
                ax.set_ylabel(title, fontsize=9)
    save_figure(
        fig,
        dest / "figure3_mri",
        pd.DataFrame(sources),
        dict(
            rule="first canonical ID per subtype, maximal mask area among 16 sampled slices for display only"
        ),
    )
    key = study.fingerprint
    status = {}

    def plot(fig, name, df):
        save_figure(fig, dest / name, df, dict(protocol=key, source=str(out)))
        status[name] = "COMPLETE"

    pilot = (
        study.root
        / "pilot"
        / f"{study.cfg.experiments.split_seeds[0]}_0"
        / study.code[:12]
        / MAIN[-1]
        / "history.csv"
    )
    first = directory(study) / f"{study.cfg.experiments.split_seeds[0]}_0" / MAIN[-1] / "selection.json"
    log = Path(read_json(first)["best"]["jobs"][0]) / "history.csv" if first.exists() else pilot
    if log.is_file():
        df = pd.read_csv(log)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
        for ax, k in zip(axes, ["accuracy", "loss"]):
            for split, color in zip(["train", "validation"], COLORS):
                ax.plot(df.epoch, df[split + "_" + k], label=split, color=color)
            ax.set(xlabel="Epoch", ylabel="MRI " + k)
            ax.legend(frameon=False)
        fig.suptitle("PACT-GBM · outer fold 0, inner fold 0" + (" · pilot" if log == pilot else ""))
        plot(fig, "figure6_learning", df.assign(source=str(log)))
    for suffix in ["internal", "external"]:
        src = out / f"patient_{suffix}.csv"
        if not src.exists():
            status["figure7_" + suffix] = "NEEDS_FILES" if suffix == "external" else "NOT_RUN"
            continue
        d = pd.read_csv(src, float_precision="round_trip")
        if not set(MAIN) <= set(d.model):
            continue
        fig, (ax, cal) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for a in (ax, cal):
            a.plot([0, 1], [0, 1], ls="--", color="gray")
        for m, label, color in zip(MAIN, LABELS, COLORS):
            g = d[d.model == m]
            x, y, _ = roc_curve(g.y, g.p)
            ax.plot(
                x,
                y,
                color=color,
                lw=2.5 if m == MAIN[-1] else 1.5,
                label=f"{label}  {roc_auc_score(g.y, g.p):.4f}",
            )
            f, p = calibration_curve(g.y, g.p, n_bins=10)
            cal.plot(p, f, "o-", color=color, label=label)
        ax.set(xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(fontsize=8, frameon=False)
        cal.set(xlabel="Mean predicted probability", ylabel="Observed fraction")
        fig.suptitle("MRI-only inference · " + suffix)
        plot(fig, "figure7_" + suffix, d)
        if suffix == "internal":
            cases = d[d.model == MAIN[-1]].copy()
            cases["error"] = np.abs(cases.y - cases.p)
            cases = (
                cases[cases.y != cases.decision]
                .sort_values(["error", "patient_id"], ascending=[False, True])
                .head(4)
            )
            if len(cases):
                fig, axes = plt.subplots(
                    1, len(cases), figsize=(2.5 * len(cases), 3), squeeze=False, layout="constrained"
                )
                for ax, (_, case) in zip(axes[0], cases.iterrows()):
                    with np.load(study.records[case.patient_id]["prepared_path"]) as im:
                        ax.imshow(im["images"][8, 3].T, cmap="gray", origin="lower")
                    ax.set_title(f"y = {case.y:.0f}, p = {case.p:.3f}", fontsize=10)
                    ax.axis("off")
                fig.suptitle("Exploratory error analysis · FLAIR, slice 9")
                plot(fig, "supplement_errors", cases)
        if suffix == "external":
            fig, (ax, b) = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
            for m, label, color in zip(MAIN, LABELS, COLORS):
                g = d[d.model == m]
                mat = confusion_matrix(g.y, g.decision, labels=[0, 1])
                tn, fp, fn, tp = mat.ravel()
                b.scatter(tn / (tn + fp), tp / (tp + fn), color=color, label=label)
            b.legend(fontsize=8)
            b.set(xlabel="Specificity", ylabel="Sensitivity")
            ax.imshow(mat, cmap="Blues")
            for (i, j), v in np.ndenumerate(mat):
                ax.text(j, i, v, ha="center", color="white" if v > mat.max() / 2 else "black")
            ax.set(xticks=[0, 1], yticks=[0, 1], ylabel="Observed", xlabel="Predicted", title="PACT-GBM")
            plot(fig, "figure4_external", d)
    if "figure4_external" not in status:
        status["figure4_external"] = gate["external"] if gate["external"] != "PASS" else "NOT_RUN"
    a = pd.read_csv(out / "table3_ablation.csv")
    b = pd.read_csv(out / "table4_anchor_sensitivity.csv")
    if "drop" in a and a["drop"].count() > 1:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        g = a.dropna(subset=["drop"])
        ax.hlines(g.model, g.drop_low, g.drop_high, color=COLORS[0])
        ax.scatter(g["drop"], g.model, color=COLORS[0])
        ax.axvline(0, ls="--", color="grey")
        ax.set_xlabel("AUROC difference from full PACT")
        if "fraction" in b and "auroc" in b:
            for m, part in b.groupby("model"):
                bx.plot(part.fraction, part.auroc, "o-", label=m)
            bx.legend(fontsize=8)
            bx.set(xlabel="Anchor fraction", ylabel="AUROC")
        else:
            bx.axis("off")
            bx.text(0.5, 0.5, "Anchor sensitivity pending", ha="center")
        plot(fig, "figure5_ablation", pd.concat([a, b]))
        if "fraction" not in b:
            status["figure5_ablation"] = "PARTIAL"
    p = pd.read_csv(out / "all_50_pathways.csv")
    if "utility" in p:
        fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
        ax.imshow(p[["utility", "weight"]].values.T, aspect="auto", cmap="viridis")
        ax.set(
            yticks=[0, 1],
            yticklabels=["Utility", "Weight"],
            xticks=np.arange(len(p)),
            xticklabels=p.pathway.str.replace("HALLMARK_", ""),
        )
        ax.tick_params(axis="x", rotation=90, labelsize=5)
        plot(fig, "supplement_utility", p)
        if "pact_rho" in p and "ridge_rho" in p and p.pact_rho.notna().any():
            fig, ax = plt.subplots()
            ax.scatter(p.ridge_rho, p.pact_rho)
            ax.set(xlabel="Ridge rho", ylabel="PACT rho")
            plot(fig, "supplement_pathway_rho", p)
    status.setdefault("supplement_pathway_rho", "INSUFFICIENT_DATA")
    write_json(dest / "status.json", status)
