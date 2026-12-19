"""Patient-level summaries computed only from saved predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, false_discovery_control, pearsonr

from pact_gbm.exceptions import DataError
from pact_gbm.training.study import MAIN, ABL
from pact_gbm.training.design import directory, INTERNAL_MODELS
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.evaluation.statistics import holm, permutation_test
from pact_gbm.data.research_audit import csv
from pact_gbm.utils.io import write_json, read_json, atomic_path
from pact_gbm.utils.hashing import file_hash

PANEL = [
    "HALLMARK_" + p
    for p in (
        "HYPOXIA",
        "ANGIOGENESIS",
        "EPITHELIAL_MESENCHYMAL_TRANSITION",
        "E2F_TARGETS",
        "G2M_CHECKPOINT",
        "MTORC1_SIGNALING",
        "INTERFERON_GAMMA_RESPONSE",
        "TNFA_SIGNALING_VIA_NFKB",
    )
]
NAMES = ["auroc", "accuracy", "sensitivity", "specificity", "balanced_accuracy", "macro_f1", "brier"]


def align(frame, ids, seeds, *, soft_vote=False):
    if (
        frame.duplicated(["patient_id", "seed"]).any()
        or frame.groupby("patient_id").true_label.nunique().max() != 1
    ):
        raise DataError("Duplicate predictions or conflicting outcomes")
    if set(frame.seed) != set(seeds) or any(
        sorted(g.patient_id) != sorted(ids) for _, g in frame.groupby("seed")
    ):
        raise DataError("Unmatched patient sets")
    if not np.array_equal(
        frame.predicted_label, (frame.predicted_probability >= frame.threshold).astype(int)
    ):
        raise DataError("Decision disagrees with stored threshold")
    data = frame.groupby("patient_id").agg(
        y=("true_label", "first"), p=("predicted_probability", "mean"), vote=("predicted_label", "mean")
    )
    data["decision"] = ((data.p >= 0.5) if soft_vote else (data.vote > 0.5)).astype(int)
    return data


def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.95996398454
    a = k / n + z * z / (2 * n)
    b = z * np.sqrt(k * (n - k) / n**3 + z * z / (4 * n * n))
    return [(a - b) / (1 + z * z / n), (a + b) / (1 + z * z / n)]


def bootstrap(y, p, n):
    rng = np.random.default_rng(17)
    a, b = [np.flatnonzero(y == k) for k in (0, 1)]
    ix = np.column_stack([rng.choice(g, (n, len(g))) for g in (a, b)])
    r = rankdata(p[ix], axis=1)[:, len(a) :].sum(1)
    return (r - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))


def summary(d, n):
    y, p = d.y.to_numpy(), d.p.to_numpy()
    metrics = classification_metrics(y, p, None, d.decision.to_numpy())
    for k in ("confusion_matrix", "class_counts", "undefined_reasons", "threshold"):
        metrics.pop(k)
    samples = bootstrap(y, p, n)
    metrics["ci_low"], metrics["ci_high"] = np.quantile(samples, [0.025, 0.975])
    for k, a, b in [("sensitivity", "tp", "fn"), ("specificity", "tn", "fp")]:
        metrics[k + "_lo"], metrics[k + "_hi"] = wilson(metrics[a], metrics[a] + metrics[b])
    return metrics, samples


def verify(frame, metrics):
    check = classification_metrics(frame.y, frame.p, None, frame.decision)
    for name in NAMES + ["tn", "tp", "fn", "fp"]:
        if not np.isclose(metrics[name], check[name], atol=1e-10, rtol=0):
            raise DataError("Inconsistent reported metric " + name)


def table(out, name, rows):
    df = pd.DataFrame(rows)
    if name.startswith("table2") or name == "table3_ablation":
        for field in NAMES[1:6]:
            if field in df:
                df[field + "_pct"] = df[field] * 100
    csv(out / (name + ".csv"), df)
    fields = [
        k
        for k in df
        if k
        in [
            "model",
            "predictor",
            "status",
            "subset",
            "gbm",
            "astro",
            "oligo",
            "total",
            "fraction",
            "anchors",
            "pathway",
            "pact_rho",
            "ridge_rho",
            "pact_er",
            "ridge_er",
            "drop",
            "delta_mm",
            "delta_shuffle",
        ]
        + NAMES
    ]
    small = df[fields].copy()
    if name == "table5_pathways":
        small = small.reindex(columns=["pathway", "pact_rho", "ridge_rho", "pact_er", "ridge_er"])
    for k in small.columns:
        if k in NAMES[1:6]:
            small[k] = small[k] * 100
        if pd.api.types.is_float_dtype(small[k]):
            best = small[k].min() if k in ("brier", "pact_er", "ridge_er") else small[k].max()
            small[k] = [
                "--" if pd.isna(v) else ("\\textbf{%.4f}" % v if v == best and k in NAMES else "%.4f" % v)
                for v in small[k]
            ]
        elif small[k].dtype == object:
            small[k] = small[k].fillna("--").astype(str).str.replace("_", r"\_", regex=False)
    small.columns = [k.replace("_", r"\_") for k in small]
    with atomic_path(out / (name + ".tex")) as path:
        path.write_text(small.to_latex(index=False, escape=False, na_rep="--"))
    return df


def classification(study, out, external=False, *, methods=None, hybrid=None):
    if hybrid is not None and (external or not study.cfg.training.regularized):
        raise DataError("Hybrid requires calibrated internal predictions")
    root = directory(study)
    e = study.cfg.experiments
    sources = sorted((root / ("external" if external else "oof")).glob("*.csv"))
    if methods is not None:
        if external:
            raise DataError("Method subset is internal only")
        sources = [p for p in sources if p.stem in methods]
    if external and sources:
        receipt = read_json(root / "external/receipt.json")
        if {p.name: file_hash(p) for p in sources} != receipt["hashes"]:
            raise DataError("External predictions do not match receipt")
    stats, frames, samples, perseed = {}, {}, {}, []
    for path in sources:
        m = path.stem
        raw = pd.read_csv(path, float_precision="round_trip")
        if set(raw.model) != {m} or set(raw.split_hash) != {study.plan["hash"]}:
            raise DataError("Prediction provenance mismatch")
        ids = (
            study.plan["ids"]
            if not external
            else sorted(
                i for i, r in study.records.items() if r["is_external"] and r["qc_status"] == "passed"
            )
        )
        soft_vote = not external and study.cfg.training.regularized
        d = align(raw, ids, e.split_seeds if not external else [-1], soft_vote=soft_vote)
        if not np.array_equal(d.y, study.y(d.index)):
            raise DataError("Outcome mismatch")
        if not external:
            for (seed, fold), g in raw.groupby(["seed", "fold"]):
                f = next(f for f in study.plan["folds"] if f["seed"] == seed and f["fold"] == fold)
                run = Path(g.run.iloc[0])
                result = read_json(run / "complete.json")
                if (
                    sorted(g.patient_id) != f["test"]
                    or run != root / f"{seed}_{fold}" / m / "refit"
                    or result["method"] != m
                    or result["seed"] != seed
                    or g.run.nunique() != 1
                    or set(g.config_hash) != {result["config_hash"]}
                    or result["probe"] != f["test"]
                    or result["fit"] != f["fit"]
                    or set(g.checkpoint_hash) != {file_hash(run / "best.pt")}
                    or not np.array_equal(g.sort_values("patient_id").predicted_probability, result["p"])
                    or not (g.threshold == result["threshold"]).all()
                ):
                    raise DataError("OOF artifact mismatch")
        if hybrid is not None:
            raw = hybrid.combine(m, raw)
            d = align(raw, ids, e.split_seeds, soft_vote=True)
            path = out.parent / "oof" / f"{m}.csv"
            csv(path, raw)
        frames[m] = d
        met, samples[m] = summary(d, e.bootstrap_resamples)
        values = []
        byseed = raw
        if external:
            byseed = pd.concat(
                [
                    pd.read_csv(root / "external/seeds" / f"{m}_{s}.csv", float_precision="round_trip")
                    for s in e.seeds
                ]
            )
            if not np.allclose(align(byseed, ids, e.seeds).p, d.p, atol=1e-12, rtol=0):
                raise DataError("External ensemble inconsistent with constituent predictions")
        for seed, g in byseed.groupby("seed"):
            sm = classification_metrics(g.true_label, g.predicted_probability, None, g.predicted_label)
            values.append(sm["auroc"])
            perseed.append(dict(model=m, seed=seed, **{k: sm[k] for k in NAMES}))
        stats[m] = dict(
            model=m,
            status="COMPLETE",
            **met,
            threshold=("calibrated mean >= 0.5" if soft_vote else "inner Youden / majority")
            if not external
            else raw.threshold.iloc[0],
            seed_auroc_mean=np.mean(values),
            seed_auroc_sd=np.std(values, ddof=1) if len(values) > 1 else None,
            source_sha256=file_hash(path),
        )
        if hybrid is not None:
            stats[m].update(
                predictor=getattr(hybrid, "name", "Spatial + MRI ensemble"),
                threshold=getattr(hybrid, "threshold", "hybrid mean >= 0.5"),
            )
    suffix = "external" if external else "internal"
    absent = (
        "NEEDS_FILES" if external and not any(r["is_external"] for r in study.records.values()) else "NOT_RUN"
    )
    main = table(
        out,
        "table2_classification_" + suffix,
        [
            stats.get(m, dict(model=m, status=absent))
            for m in (
                (methods if methods is not None else INTERNAL_MODELS)
                if study.cfg.training.fixed_epochs
                else MAIN + ["adapted_mm_ef", "adapted_mm_lf"]
            )
        ],
    )
    for _, row in main.iterrows():
        if row.model in frames:
            verify(frames[row.model], row)
    if not frames:
        return frames
    csv(out / f"per_seed_{suffix}.csv", perseed)
    csv(
        out / f"patient_{suffix}.csv", pd.concat([d.reset_index().assign(model=m) for m, d in frames.items()])
    )
    if methods is not None:
        return frames
    pact = MAIN[-1]
    ab = []
    for m in [pact] + ABL:
        row = stats.get(m, dict(model=m, status="NOT_RUN")).copy()
        if m in frames and pact in frames:
            row["drop"] = stats[pact]["auroc"] - stats[m]["auroc"]
            row["drop_low"], row["drop_high"] = np.quantile(samples[pact] - samples[m], [0.025, 0.975])
        ab.append(row)
    if not external:
        table(out, "table3_ablation", ab)
    if pact in frames:
        tests = []
        for m in (MAIN[1], "within_class_gene_shuffle"):
            if m in frames:
                d = frames[pact]
                item = permutation_test(d.y, d.p, frames[m].p, e.permutations)
                item["ci"] = np.quantile(samples[pact] - samples[m], [0.025, 0.975])
            else:
                item = {"p_value": None, "status": "NOT_RUN"}
            tests.append(dict(comparator=m, **item))
        for r, q in zip(tests, holm([r["p_value"] for r in tests], 2)):
            r["holm"] = q
        write_json(out.parent / "statistics" / f"{suffix}.json", tests)
    return frames


def sensitivity(study, out):
    e = study.cfg.experiments
    rows, extra = [], []
    for path in sorted((directory(study) / "sensitivity").glob("*/*/status.json")):
        info = read_json(path)
        params = info["params"]
        row = dict(model=path.parent.name, status=info["status"], scenario=path.parents[1].name, **params)
        row["reason"] = info.get("reason")
        if info["status"] == "COMPLETE":
            d = pd.read_csv(path.parent / "oof.csv", float_precision="round_trip")
            agg = align(d, study.plan["ids"], e.split_seeds)
            met, _ = summary(agg, e.bootstrap_resamples)
            row.update(**met, anchors=d.groupby(["seed", "fold"]).anchors.first().mean())
        (rows if "anchor_fraction" in params else extra).append(row)
    if rows:
        frame = pd.DataFrame(rows)
        csv(out / "anchor_runs.csv", frame)
        items = []
        for (fraction, m), g in frame.groupby(["anchor_fraction", "model"]):
            item = dict(fraction=fraction, model=m, status="|".join(sorted(set(g.status))))
            item["reason"] = " | ".join(sorted(set(g.reason.dropna())))
            if (g.status == "MM_MOE_FALLBACK").all():
                item["anchors"] = 0
            if (g.status == "COMPLETE").all():
                item.update({k: g[k].mean() for k in ["anchors", "auroc", "accuracy"]})
                draws = []
                for scenario in g.scenario:
                    raw = pd.read_csv(
                        directory(study) / "sensitivity" / scenario / m / "oof.csv",
                        float_precision="round_trip",
                    )
                    d = align(raw, study.plan["ids"], e.split_seeds)
                    draws.append(bootstrap(d.y.to_numpy(), d.p.to_numpy(), e.bootstrap_resamples))
                item["ci_low"], item["ci_high"] = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
                item["selection_sd"] = g.auroc.std()
                for name, key in [(MAIN[1], "delta_mm"), ("within_class_gene_shuffle", "delta_shuffle")]:
                    match = frame[(frame.anchor_fraction == fraction) & (frame.model == name)]
                    if len(match) == len(g) and (match.status == "COMPLETE").all():
                        item[key] = item["auroc"] - match.auroc.mean()
            items.append(item)
    else:
        items = [dict(status="NOT_RUN")]
    table(out, "table4_anchor_sensitivity", items)
    csv(out / "hyperparameter_sensitivity.csv", extra or [dict(status="NOT_RUN")])


def within(x, y):
    ranks = np.zeros_like(x, dtype=float)
    for c in np.unique(y):
        loc = y == c
        ranks[loc] = (rankdata(x[loc]) - 0.5) / loc.sum() - 0.5
    return ranks


def pathways(study, out):
    path = directory(study) / "oof/pact_gbm.csv"
    if not path.exists():
        table(out, "table5_pathways", [dict(pathway=p, status="NOT_RUN") for p in PANEL])
        csv(out / "all_50_pathways.csv", [dict(pathway=p, status="NOT_RUN") for p in study.names])
        return
    data, weights, utility = [], [], []
    for run in pd.read_csv(path).run.unique():
        record = read_json(Path(run) / "complete.json")
        expected = [p for p in record["probe"] if p in study.rna]
        if not expected:
            continue
        with np.load(Path(run) / "pathways.npz") as archive:
            z = dict(archive)
            if (
                z["ids"].tolist() != expected
                or z["names"].tolist() != study.names
                or not np.array_equal(z["y"], study.y(expected))
            ):
                raise DataError("Pathway reference membership mismatch")
            weights.append(z["weights"])
            utility.append(z["utility"])
            for i, pid in enumerate(z["ids"]):
                for k, name in enumerate(z["names"]):
                    if z["valid"][i, k]:
                        data.append(
                            dict(
                                patient_id=pid,
                                pathway=name,
                                y=z["y"][i],
                                ref=z["ref"][i, k],
                                pact=z["pact"][i, k] if z["weights"][k] > 0 else np.nan,
                                ridge=z["ridge"][i, k] if z["ridge_valid"][i, k] else np.nan,
                                run=run,
                            )
                        )
    csv(
        out / "pathway_predictions.csv",
        data,
        columns=["patient_id", "pathway", "y", "ref", "pact", "ridge", "run"],
    )
    if not data:
        rows = [
            dict(pathway=name, status="INSUFFICIENT_DATA", reason="No valid held-out pair")
            for name in study.names
        ]
        csv(out / "all_50_pathways.csv", rows)
        table(out, "table5_pathways", [r for r in rows if r["pathway"] in PANEL])
        return
    raw = pd.DataFrame(data)
    if raw.duplicated(["patient_id", "pathway", "run"]).any():
        raise DataError("Duplicate pathway measurements within a refit")
    # Predictions must cover exactly the repeats used to construct their reference.
    grouped = raw.groupby(["patient_id", "pathway"])
    df = grouped.mean(numeric_only=True)
    for method in ("pact", "ridge"):
        complete = grouped[method].count() == len(study.cfg.experiments.split_seeds)
        df.loc[~complete, method] = np.nan
    df = df.reset_index()
    rows = []
    for k, name in enumerate(study.names):
        d = df[df.pathway == name]
        ref, y = d.ref.to_numpy(), d.y.to_numpy()
        row = dict(
            pathway=name,
            n=len(y),
            active_refits=int(np.count_nonzero(np.array(weights)[:, k] > 0)),
            total_refits=len(weights),
            utility=np.mean(np.array(utility)[:, k]),
            utility_sd=np.std(np.array(utility)[:, k], ddof=1),
            weight=np.mean(np.array(weights)[:, k]),
            weight_sd=np.std(np.array(weights)[:, k], ddof=1),
        )
        if len(y) < 3 or (ref @ ref) < 1e-12:
            row.update(status="INSUFFICIENT_DATA", reason="too few pairs or zero residual denominator")
        else:
            row.update(status="COMPLETE", class_mean_er=1.0, class_mean_mse=np.mean(ref**2))
            for method in ("pact", "ridge"):
                p = d[method].to_numpy()
                row[method + "_n"] = int(np.isfinite(p).sum())
                if not np.isfinite(p).all():
                    row[method + "_reason"] = "incomplete trained support across patients"
                    row["status"] = "PARTIAL_SUPPORT"
                    continue
                a, b = within(ref, y), within(p, y)
                row[method + "_mse"] = np.mean((ref - p) ** 2)
                row[method + "_er"] = row[method + "_mse"] / row["class_mean_mse"]
                if a.std() * b.std() == 0:
                    row[method + "_reason"] = "constant within-class ranks"
                    continue
                row[method + "_rho"], row[method + "_p"] = pearsonr(a, b)
                rng = np.random.default_rng(17)
                ix = np.column_stack(
                    [
                        rng.choice(
                            np.where(y == c)[0],
                            (study.cfg.experiments.bootstrap_resamples, int((y == c).sum())),
                        )
                        for c in np.unique(y)
                    ]
                )

                def rankboot(x):
                    return np.hstack(
                        [
                            (rankdata(x[ix[:, y[ix[0]] == c]], axis=1) - 0.5) / (y == c).sum() - 0.5
                            for c in np.unique(y)
                        ]
                    )

                left, r = rankboot(ref), rankboot(p)
                den = np.linalg.norm(left, axis=1) * np.linalg.norm(r, axis=1)
                rho = (left * r).sum(1)[den > 0] / den[den > 0]
                if len(rho):
                    row[method + "_lo"], row[method + "_hi"] = np.quantile(rho, [0.025, 0.975])
                for c in np.unique(y):
                    loc = y == c
                    if loc.sum() >= 3 and a[loc].std() * b[loc].std() > 0:
                        row[method + "_rho_" + str(int(c))] = pearsonr(a[loc], b[loc]).statistic
        supported = d.dropna(subset=["pact"])
        if len(supported) >= 3 and supported.ref.std() > 0 and supported.pact.std() > 0:
            rr = within(supported.ref.to_numpy(), supported.y.to_numpy())
            pp = within(supported.pact.to_numpy(), supported.y.to_numpy())
            if rr.std() * pp.std() > 0:
                row["exploratory_supported_rho"] = pearsonr(rr, pp).statistic
                row["exploratory_supported_er"] = np.sum((supported.ref - supported.pact) ** 2) / np.sum(
                    supported.ref**2
                )
        for method in ("pact", "ridge"):
            for metric in ("rho", "er", "mse", "lo", "hi"):
                row.setdefault(method + "_" + metric, None)
        rows.append(row)
    for m in ("pact", "ridge"):
        use = [r for r in rows if m + "_p" in r]
        if use:
            for r, q in zip(use, false_discovery_control([r[m + "_p"] for r in use])):
                r[m + "_q"] = q
    csv(out / "all_50_pathways.csv", rows)
    table(out, "table5_pathways", [next(r for r in rows if r["pathway"] == p) for p in PANEL])
