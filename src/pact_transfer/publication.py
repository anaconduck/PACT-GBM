"""Patient-level reporting, isolated inner trajectories and diagnostics."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import binomtest, rankdata, spearmanr, false_discovery_control
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from pact_gbm.evaluation.internal import paired_changes
from pact_gbm.evaluation.manuscript import bootstrap
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.evaluation.statistics import holm
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.data.research_audit import csv
from pact_gbm.utils.io import read_json, atomic_path
from pact_gbm.exceptions import DataError
from .baselines import FUSION, CLASSICAL, GUIDED, predict
from .model import CONTROLS, MASSES
from .baselines import fit_baseline
from .substudies import MAIN
from .journal import journal, supplements, alignment_plot, pooled, RNA_MODELS, ABLATE
from .figures import save
from .diagnostics import confusion_panel
from .diagnostics import pathway_probe, overview, sensitivity


def validation_history(study, features, fold, epochs):
    cut = fold["inner"][0]
    fit, val = cut["fit"], cut["test"]
    genes = study.plan["genes"]
    assert_disjoint(fit, val, fold["test"], genes)
    if sorted(fit + val) != sorted(fold["fit"]):
        raise DataError("Invalid validation membership")
    keys = [k for k in fit if k in study.rna] + genes
    z, m = study.raw(keys)
    records = []
    for method in FUSION:
        _, audit = fit_baseline(
            np.stack([features[i] for i in fit]),
            study.y(fit),
            fit,
            variant=method,
            seed=fold["seed"],
            epochs=epochs,
            bank=(keys, np.where(m, z, np.nan), study.y(keys)),
            validation=(np.stack([features[i] for i in val]), study.y(val)),
        )
        records.extend(dict(model=method, **r) for r in audit["validation"])
    return records


def permutation(y, a, b, n=5000):
    """Vectorized equivalent of swapping scores per patient with the same labels."""
    y = np.asarray(y, dtype=bool)

    def auc(x):
        k = y.sum()
        return (rankdata(x, axis=1)[:, y].sum(1) - k * (k + 1) / 2) / (k * (len(y) - k))

    observed = abs(auc(a[None]) - auc(b[None]))[0]
    rng = np.random.default_rng(17)
    hits = 0
    for start in range(0, n, 128):
        swap = rng.random((min(128, n - start), len(y))) < 0.5
        d = auc(np.where(swap, b, a)) - auc(np.where(swap, a, b))
        hits += int(np.sum(np.abs(d) >= observed - 1e-12))
    return (hits + 1) / (n + 1)


def comparisons(frames, family_size=None, *, reference="pact"):
    ref = frames[reference]
    y, a = ref.y.to_numpy(), ref.p.to_numpy()
    draws = bootstrap(y, a, 2000)
    rows = []
    for name, other in frames.items():
        if name == reference:
            continue
        change = paired_changes(ref, other)
        b = other.loc[ref.index].p.to_numpy()
        lo, hi = np.quantile(draws - bootstrap(y, b, 2000), [0.025, 0.975])
        k = change["corrected"]
        d = k + change["newly_wrong"]
        rows.append(
            dict(
                reference=reference,
                model=name,
                **change,
                delta_auc=roc_auc_score(y, a) - roc_auc_score(y, b),
                lo=lo,
                hi=hi,
                p=permutation(y, a, b),
                mcnemar=binomtest(k, d).pvalue if d else 1.0,
            )
        )
    for row, p in zip(rows, holm([r["p"] for r in rows], family_size=family_size), strict=True):
        row["holm"] = p
    return pd.DataFrame(rows)


def curves(folder, frames, title, filename="F04_discrimination"):
    fig = Figure(figsize=(15, 5), layout="constrained")
    roc, pr, cal = fig.subplots(1, 3)
    for name, frame in frames.items():
        y, p = frame.y, frame.p
        f, t, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        observed, expected = calibration_curve(y, p, n_bins=5, strategy="quantile")
        roc.plot(f, t, label=name)
        pr.step(rec, prec, where="post")
        cal.plot(expected, observed, marker=".")
    roc.legend(fontsize=7)
    for ax in (roc, cal):
        ax.plot([0, 1], [0, 1], "--", color="gray")
    roc.set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC")
    pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    cal.set(xlabel="Mean probability", ylabel="Observed frequency", title="Calibration")
    fig.suptitle(title)
    save(fig, folder, filename)


def publish(study, base, df, frames, results, paths):
    folder = base / "publication"
    folder.mkdir(exist_ok=True)
    protocol = read_json(base / "protocol.json")

    def panel(names):
        return pd.DataFrame(
            [
                dict(model=k, **results[k])
                if k in results
                else dict(model=k, unavailable=protocol["unavailable"].get(k, "not run"))
                for k in names
            ]
        )

    subjects = []
    for i in study.plan["ids"] + study.plan["genes"]:
        r = study.records[i]
        subjects.append(
            dict(
                subtype=r["subtype"],
                age=pd.to_numeric(r.get("age"), errors="coerce"),
                modality="RNA" if i in study.plan["genes"] else ("MRI+RNA" if i in study.rna else "MRI"),
            )
        )
    demo = (
        pd.DataFrame(subjects)
        .groupby(["modality", "subtype"])
        .age.agg(["size", "median", "min", "max"])
        .reset_index()
    )
    overview(folder, pd.DataFrame(subjects))
    confusion_panel(folder, {k: frames[k] for k in ("pact", "primary_only", *CLASSICAL, *GUIDED)})
    stats = comparisons(frames, len(frames) - 1 + len(protocol["unavailable"]))
    impacts = []
    perf, paired, validation = [], [], []
    projection, extra, missing = [], [], {}
    for j, fold in enumerate(study.plan["folds"]):
        seed, k = fold["seed"], fold["fold"]
        loc = base / "folds" / f"{seed}_{k}"
        body = read_json(loc / "complete.json")["body"]
        fit, test = fold["fit"], fold["test"]
        for name, m in body["info"].items():
            perf.append(
                dict(
                    model=name,
                    seed=seed,
                    fold=k,
                    fit_seconds=m["fit_seconds"],
                    inference_ms=1000 * m["predict_seconds"] / len(test),
                    bytes=(loc / f"{name}.npz").stat().st_size,
                    transport=m.get("transport", {}).get("status"),
                    active=m["active"],
                )
            )
        meta = body["info"]["pact"]
        validation.extend(dict(seed=seed, fold=k, **row) for row in meta["curves"])
        impacts.extend(sensitivity(study, loc, fold))
        subs = meta["substudies"]
        missing.update(subs["missing"])
        for name, probabilities in subs["scores"].items():
            extra.extend(
                dict(model=name, patient_id=i, seed=seed, p=p)
                for i, p in zip(test, probabilities, strict=True)
            )
        if j == 0:
            alignment_plot(folder, meta, study.names, seed, k)
        for row in meta["cuts"]:
            if set(row["held_out"]) & set(row["transform_fit"] + row["ridge_fit"]):
                raise DataError("Inner leakage")
        ids = [i for i in test if i in study.rna]
        if not ids:
            continue
        probes, rna_predictions = pathway_probe(study, fit, ids, seed)
        projection.extend(probes)
        paired.extend(rna_predictions)
        raw, mask = study.raw(ids)
        raw = np.where(mask, raw, np.nan)
        x = np.stack([study.descriptors[i] for i in ids])
        for name in FUSION:
            with np.load(loc / f"{name}.npz", allow_pickle=False) as state:
                values = predict(name, x, state, rna=raw)
            paired.extend(
                dict(model=name, patient_id=i, p=p, seed=seed) for i, p in zip(ids, values, strict=True)
            )
    paired_df = pd.DataFrame(paired)
    pair_ids = sorted(i for i in study.plan["ids"] if i in study.rna)
    paired_frames = {k: frames[k].loc[pair_ids] for k in (*MAIN, *CLASSICAL)}
    for name in (*FUSION, *RNA_MODELS):
        values = pooled(paired_df, name, pair_ids, study.cfg.experiments.split_seeds)
        paired_frames[name + "_complete"] = pd.DataFrame(
            dict(y=study.y(pair_ids), p=values, decision=(values >= 0.5).astype(int)), index=pair_ids
        )
    curves(
        folder,
        {k: paired_frames[k + "_complete"] for k in FUSION},
        "Paired cohort · MRI and RNA inference",
        "F04_A_complete",
    )
    curves(folder, {k: paired_frames[k] for k in MAIN}, "Paired cohort · MRI inference", "F04_B_MRI")
    csv(folder / "additional_oof.csv", extra)
    csv(folder / "paired_predictions.csv", paired_df)
    perf = pd.DataFrame(perf)
    csv(folder / "resources_by_fold.csv", perf)
    history = pd.DataFrame(validation)
    csv(folder / "inner_history.csv", history)
    fig = Figure(figsize=(11, 9), layout="constrained")
    for axes, (name, group) in zip(fig.subplots(len(FUSION), 3), history.groupby("model"), strict=True):
        agg = group.groupby("epoch").mean(numeric_only=True)
        for ax, field in zip(axes, ("accuracy", "loss", "auroc"), strict=True):
            for prefix in ("train", "validation"):
                key = prefix + "_" + field
                if key in agg:
                    ax.plot(agg.index, agg[key], label=prefix)
            ax.set(xlabel="Epoch", title=f"{name} · {field.upper()}")
            ax.legend(fontsize=7)
    fig.suptitle("MRI branch · first inner split per outer fold · diagnostic only")
    save(fig, folder, "S01_inner_curves")
    bio = pd.DataFrame(paths).groupby("pathway")[["weight", "r2", "matching_gain"]].mean()
    if impacts:
        impact = pd.DataFrame(impacts)
        csv(folder / "feature_sensitivity.csv", impact)
        fig = Figure(figsize=(8, 4), layout="constrained")
        ax = fig.subplots()
        importance = impact.groupby(["patient_id", "group"]).delta.mean().abs().groupby("group").mean()
        importance.sort_values().plot.barh(ax=ax, color="#247d84")
        ax.set(
            xlabel="Mean absolute change in OOF probability",
            title="PACT · replacing a feature group with its training mean",
        )
        save(fig, folder, "feature_sensitivity")
    for field in ("outer_oof_r2", "outer_oof_rho", "p_descriptive", "bh_descriptive"):
        bio[field] = np.nan
    if projection:
        csv(
            folder / "outer_pathway_probe.csv",
            projection,
            columns=["patient_id", "pathway", "truth", "predicted"],
        )
        data = (
            pd.DataFrame(projection, columns=["id", "pathway", "truth", "predicted"])
            .groupby(["pathway", "id"])
            .mean()
        )
        for name, g in data.groupby(level=0):
            if len(g) >= 6 and g.truth.nunique() > 1:
                bio.loc[name, "outer_oof_r2"] = (
                    1 - ((g.truth - g.predicted) ** 2).sum() / ((g.truth - g.truth.mean()) ** 2).sum()
                )
            if len(g) >= 6 and g.nunique().min() > 1:
                rho, p = spearmanr(g.truth, g.predicted)
                bio.loc[name, ["outer_oof_rho", "p_descriptive"]] = [rho, p]
        if "p_descriptive" in bio:
            bio["bh_descriptive"] = np.where(
                bio.p_descriptive.notna(), false_discovery_control(bio.p_descriptive.fillna(1)), np.nan
            )
    tables = journal(study, frames, paired_df, pd.DataFrame(extra), missing, bio, results)
    # Compare each complete fusion against each conventional single input on identical test patients.
    fusion_tests = pd.concat(
        [
            comparisons(
                {k: paired_frames[k] for k in (reference, "logistic", "rna_only_complete")},
                reference=reference,
            )
            for reference in ("ef_complete", "lf_complete")
        ],
        ignore_index=True,
    )
    fusion_tests["holm"] = holm(fusion_tests.p.tolist())
    # Hold weights fixed and vary only RNA access at inference.
    access_tests = pd.concat(
        [
            comparisons(
                {key: paired_frames[key] for key in (name + "_complete", name)}, reference=name + "_complete"
            )
            for name in FUSION
        ],
        ignore_index=True,
    )
    access_tests["holm"] = holm(access_tests.p.tolist())
    paired_tests = comparisons(
        {k: paired_frames[k] for k in (*MAIN, *CLASSICAL, *(r + "_complete" for r in RNA_MODELS))}
    )
    ablation_stats = stats[stats.model.isin(ABLATE)].set_index("model")
    for col in ("lo", "hi", "corrected", "newly_wrong", "holm"):
        tables["T05_ablation"]["auc_ci95_" + col if col in ("lo", "hi") else col] = [
            ablation_stats.loc[k, col] if k != "pact" else None for k in ABLATE
        ]
    tables.update(
        T01_cohort=demo,
        T05_extended=pd.read_csv(base / "ablation_diagnostics.csv"),
        S_ranking_strength=pd.read_csv(base / "ranking_strength.csv"),
        S_classical=panel((*CLASSICAL, "primary_only", "pact")),
        S_controls=panel(("primary_only", "shuffle", *CONTROLS, "regression", "pact")),
        S_statistics=stats,
        S_paired_statistics=paired_tests,
        S_fusion_vs_unimodal=fusion_tests,
        S_inference_gap=access_tests,
        S_mass=panel((*MASSES, "pact", "full_ot")),
        S_resources=perf.groupby("model")[["fit_seconds", "inference_ms", "bytes"]].mean().reset_index(),
    )
    if "deep_only" in frames:
        tables["Accuracy_order"] = pd.read_csv(base / "accuracy_order.csv")
        tables["T05_progressive"] = pd.read_csv(base / "progressive.csv")
    if "raw_full_uniform" in frames:
        tables["RNA_steps"] = pd.read_csv(base / "rna_steps.csv")
    tables = dict(sorted(tables.items(), key=lambda row: (row[0].startswith("S"), row[0])))
    for name, table in tables.items():
        csv(folder / (name + ".csv"), table)
    with atomic_path(folder / "internal.xlsx") as path:
        with path.open("wb") as stream, pd.ExcelWriter(stream, engine="openpyxl") as writer:
            for key, table in tables.items():
                table.to_excel(writer, sheet_name=key, index=False)
    curves(folder, {k: frames[k] for k in MAIN}, "Internal · MRI inference")
    # Stable figure numbers while retaining the public quick-run output paths.
    for original, target in (("training_loss", "S02_convergence"), ("pathways", "S05_all_pathways")):
        with atomic_path(folder / f"{target}.pdf") as dest:
            dest.write_bytes((base / "figures" / f"{original}.pdf").read_bytes())
    fig = Figure(figsize=(8, 7), layout="constrained")
    ax = fig.subplots()
    for i, r in stats.iterrows():
        ax.plot([r.lo, r.hi], [i, i], color="#276678")
        ax.scatter(r.delta_auc, i, color="#143642")
    ax.axvline(0, ls="--", color="grey")
    ax.set_yticks(range(len(stats)), stats.model)
    ax.set(xlabel="AUROC difference · PACT minus comparator · paired bootstrap 95% CI")
    save(fig, folder, "forest")
    seed_rows = []
    for (method, seed), g in df.groupby(["model", "seed"]):
        seed_rows.append(
            dict(model=method, seed=seed, **classification_metrics(g.true_label, g.predicted_probability))
        )
    csv(folder / "seed_metrics.csv", seed_rows)
    supplements(folder, tables, pd.DataFrame(seed_rows), frames)
    leaders = {}
    for key, panel_data in (
        ("paired_complete", tables["T03_multimodal"].query("group == 'A'")),
        ("paired_mri", tables["T03_multimodal"].query("group == 'B'")),
        ("full_mri", tables["T04_full"]),
        ("ablation", tables["T05_ablation"]),
    ):
        leaders[key] = {
            field: panel_data.loc[panel_data["best_" + field], "method"].tolist()
            for field in ("auroc", "accuracy")
        }
        print(
            f"{key} | highest AUROC {', '.join(leaders[key]['auroc'])} | highest accuracy {', '.join(leaders[key]['accuracy'])}"
        )
    print(tables["T02_unimodal"].to_string(index=False))
    print("Full PACT minus variant on all MRI patients (accuracy in percentage points)")
    print(
        tables["T05_ablation"][
            ["method", "full_minus_variant_accuracy_pp", "full_minus_variant_auroc", "holm"]
        ].to_string(index=False)
    )
    return dict(tables=list(tables), leaders=leaders, unavailable={**protocol["unavailable"], **missing})
