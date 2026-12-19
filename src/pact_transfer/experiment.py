"""Internal evaluation. Each held-out patient contributes one probability per split seed."""

import argparse
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from pact_gbm.config import load_config
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.data.research_audit import csv
from pact_gbm.evaluation.internal import paired_changes
from pact_gbm.evaluation.manuscript import align, bootstrap, wilson
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.evaluation.statistics import permutation_test
from pact_gbm.exceptions import DataError, PactError
from pact_gbm.paired_rank.features import read_patient
from pact_gbm.training.study import Study
from pact_gbm.utils.hashing import file_hash, object_hash, implementation_hash, array_hash
from pact_gbm.utils.io import read_json, write_json, save_npz
from .context import context
from .blend import BLENDS, estimate, combine
from .figures import render
from .model import (
    STRENGTH,
    FEATURE_STAGES,
    EXPLORATORY,
    MRI_CONTROLS,
    VARIANTS,
    EPOCHS,
    EXTENDED,
    FRACTIONS,
    fit_partition,
)
from .baselines import BASELINES, CLASSICAL, fit_baseline, predict
from .publication import publish, validation_history
from .routing import ROUTES, PARAMS
from .substudies import refit, SHUFFLES

ABLATION_RUN = (*EXTENDED, *EXPLORATORY)
FULL = (*ABLATION_RUN, *BASELINES, *ROUTES, *BLENDS)
ROUTING_RUN = ("pact", "primary_only", "moe", *ROUTES, *BLENDS)


def descriptors(study):
    features = {}
    for pid in study.plan["ids"]:
        base = read_patient(study, pid)
        with np.load(study.records[pid]["prepared_path"], allow_pickle=False) as data:
            features[pid] = np.r_[base, context(data["images"])]
        if len(features) % 10 == 0:
            print(f"MRI descriptors {len(features)}/{len(study.plan['ids'])}", flush=True)
    return features


def get_fold(study, features, fold, folder, protocol, variants, epochs=EPOCHS):
    fit, test = fold["fit"], fold["test"]
    genes = study.plan["genes"]
    assert_disjoint(fit, test, genes)
    if sorted(fit + test) != sorted(study.plan["ids"]) or any(
        study.records[i]["is_external"] for i in fit + test + genes
    ):
        raise DataError("Invalid internal partition")
    marker = folder / "complete.json"
    key = object_hash([protocol, fold, variants, epochs])
    paths = {v: folder / f"{v}.npz" for v in variants}
    if marker.exists():
        saved = read_json(marker)
        if (
            saved["key"] != key
            or saved["checksum"] != object_hash(saved["body"])
            or saved["body"]["hashes"] != {v: file_hash(p) for v, p in paths.items()}
        ):
            raise DataError("Fold integrity failure")
        body = saved["body"]
        if body["test"] != test:
            raise DataError("Fold test order mismatch")
        held = np.stack([features[i] for i in test])
        for method, path in paths.items():
            with np.load(path, allow_pickle=False) as state:
                replay = predict(method, held, state)
            if not np.array_equal(np.shape(body["scores"][method]), replay.shape) or not np.allclose(
                body["scores"][method], replay, atol=1e-12, rtol=0
            ):
                raise DataError("Stored predictions disagree with MRI export")
        return body
    x, z = [np.stack([features[i] for i in g]) for g in (fit, test)]
    y = study.y(fit)
    bank = None
    if any(v not in (*MRI_CONTROLS, *CLASSICAL) for v in variants):
        keys = [i for i in fit if i in study.rna] + genes
        values, valid = study.raw(keys)
        bank = (keys, np.where(valid, values, np.nan), study.y(keys))
    info, scores = {}, {}
    mixtures = None
    for variant, path in paths.items():
        start = perf_counter()
        params = dict(
            bank=None if variant in (*MRI_CONTROLS, *CLASSICAL) else bank,
            variant=variant,
            seed=fold["seed"],
            epochs=epochs,
        )
        if variant in BLENDS:
            if mixtures is None:
                shared_start = perf_counter()
                mixtures = estimate(
                    x,
                    y,
                    fit,
                    bank,
                    fold["seed"],
                    epochs,
                    study.cfg.experiments.transport_mass,
                    study.cfg.experiments.max_edges,
                )
                shared_seconds = perf_counter() - shared_start
            start = perf_counter()
            info[variant] = dict(
                history=[],
                fit=fit,
                active=mixtures[variant]["weight"] > 0,
                shared_seconds=shared_seconds,
                **mixtures[variant],
            )
            state = combine(paths, BLENDS[variant], mixtures[variant]["weight"])
        elif variant in ROUTES:
            state, info[variant] = fit_baseline(
                x,
                y,
                fit,
                **params,
                mass=study.cfg.experiments.transport_mass,
                max_edges=study.cfg.experiments.max_edges,
            )
        elif variant in BASELINES:
            state, info[variant] = fit_baseline(x, y, fit, **params)
        else:
            state, info[variant] = fit_partition(
                x,
                y,
                fit,
                **params,
                mass=study.cfg.experiments.transport_mass,
                max_edges=study.cfg.experiments.max_edges,
            )
        info[variant]["fit_seconds"] = perf_counter() - start
        if variant in BLENDS:
            info[variant]["fit_seconds"] += (
                shared_seconds + info["pact"]["fit_seconds"] + info[BLENDS[variant]]["fit_seconds"]
            )
        start = perf_counter()
        scores[variant] = predict(variant, z, state)
        info[variant]["predict_seconds"] = perf_counter() - start
        if variant == "pact" and "inner" in fold and "mkd" in variants:
            info[variant]["curves"] = validation_history(study, features, fold, epochs)
        save_npz(path, **state)
        with np.load(path, allow_pickle=False) as saved:
            if not np.allclose(scores[variant], predict(variant, z, saved), atol=1e-12, rtol=0):
                raise DataError("Export replay mismatch")
    if "mkd" in variants:
        info["pact"]["substudies"] = refit(x, y, fit, z, bank, fold["seed"], epochs, study.cfg.experiments)
    body = dict(info=info, scores=scores, test=test, hashes={k: file_hash(p) for k, p in paths.items()})
    write_json(marker, dict(key=key, body=body, checksum=object_hash(body)))
    return body


def report(study, base, rows, paths, history, variants):
    df = pd.DataFrame(rows)
    df["true_label"] = study.y(df.patient_id)
    results, frames = {}, {}
    for method in variants:
        g = df[df.model == method]
        frame = align(g, study.plan["ids"], study.cfg.experiments.split_seeds, soft_vote=True)
        frames[method] = frame
        y, p = frame.y.to_numpy(), frame.p.to_numpy()
        m = classification_metrics(y, p)
        results[method] = dict(
            **m,
            accuracy_ci=wilson(m["tp"] + m["tn"], len(y)),
            auroc_ci=np.quantile(bootstrap(y, p, 2000), [0.025, 0.975]),
        )
        print(
            f"{method} | {m['tp'] + m['tn']}/{len(y)} | accuracy {m['accuracy']:.2%} | AUROC {m['auroc']:.4f}"
        )
    route_only = "pact_route" in frames and "mkd" not in frames
    main, baseline = ("pact_hybrid", "pact") if route_only else ("pact", "primary_only")
    ref, control = frames[main], frames[baseline]
    summary = dict(
        metrics=results,
        paired=paired_changes(ref, control),
        permutation=permutation_test(ref.y.to_numpy(), ref.p.to_numpy(), control.p.to_numpy()),
        active_folds=sum(r["active"] for r in paths if r["pathway"] == study.names[0]),
        folds=len(study.plan["folds"]),
        external_validation="not_run",
    )
    change = summary["paired"]
    print(
        f"{main} vs {baseline} | corrected {change['corrected']} | newly wrong {change['newly_wrong']} | "
        f"accuracy {change['delta_accuracy_pp']:+.2f} pp | AUROC {results[main]['auroc'] - results[baseline]['auroc']:+.4f}",
        flush=True,
    )
    render(base, {k: v for k, v in frames.items() if k in VARIANTS}, history, paths)
    if "no_pilot" in frames:
        from .ablation import report_ablation

        table = report_ablation(base, frames, study.plan, base)
        print(table[["method", "accuracy", "auroc", "brier", "changed_decisions"]].to_string(index=False))
    if "mkd" in frames:
        summary["publication"] = publish(study, base, df, frames, results, paths)
        summary["fold_checksums"] = {
            f"{f['seed']}_{f['fold']}": read_json(
                base / "folds" / f"{f['seed']}_{f['fold']}" / "complete.json"
            )["checksum"]
            for f in study.plan["folds"]
        }

    csv(base / "oof.csv", df)
    csv(base / "pathways.csv", paths)
    csv(base / "training.csv", history)
    csv(base / "comparison.csv", [dict(model=k, **m) for k, m in results.items()])
    outputs = [base / f"{name}.csv" for name in ("oof", "comparison", "training", "pathways")]
    outputs.extend(
        base / "figures" / f"{name}.pdf" for name in ("roc_pr", "confusion", "training_loss", "pathways")
    )
    if "no_pilot" in frames:
        outputs.extend(
            base / name
            for name in (
                "ablation_diagnostics.csv",
                "ablation_diagnostics.pdf",
                "ranking_strength.csv",
                "ablation.xlsx",
            )
        )
    if "deep_only" in frames:
        outputs.extend(
            base / f"{k}.{ext}" for k in ("progressive", "accuracy_order") for ext in ("csv", "pdf")
        )
    if "raw_full_uniform" in frames:
        outputs.extend([base / "rna_steps.csv", base / "rna_steps.pdf"])
    if "pact_route" in frames:
        from .routing_report import routing_report

        summary["routing"] = routing_report(base, study.plan, results, frames)
        if route_only:
            summary["active_folds"] = summary["routing"]["active_folds"]
        outputs.extend((base / "routing").glob("*"))
    summary["checksums"] = {str(f.relative_to(base)): file_hash(f) for f in outputs}
    if "publication" in summary:
        summary["checksums"].update(
            {str(f.relative_to(base)): file_hash(f) for f in (base / "publication").rglob("*") if f.is_file()}
        )
    write_json(base / "summary.json", summary)
    print(f"Transfer aktif {summary['active_folds']}/{summary['folds']} | {base / 'summary.json'}")
    return summary


def run(cfg, variants):
    weights = cfg.path(cfg.model.weights)
    if (
        cfg.synthetic
        or cfg.data.external_manifest
        or not cfg.experiments.spatial_features
        or not weights.is_file()
        or file_hash(weights) != cfg.model.weights_sha256
    ):
        raise DataError("Expected verified local ResNet18 weights and internal Spatial caches")
    print("Verifying internal data and feature caches...", flush=True)
    study = Study(cfg, internal=True)
    unavailable = {}
    for method in FRACTIONS:
        if method not in variants:
            continue
        fraction = int(method.split("_")[1]) / 100
        for fold in study.plan["folds"]:
            pairs = [i for i in fold["fit"] if i in study.rna]
            if np.ceil(np.bincount(study.y(pairs), minlength=2) * fraction).min() < 6:
                unavailable[method] = "Insufficient exposed pairs in at least one fold (<6 per class)"
                break
    for method, reason in unavailable.items():
        print(f"{method}: unavailable ({reason})", flush=True)
    variants = tuple(k for k in variants if k not in unavailable)
    features = descriptors(study)
    study.descriptors = features
    if any(k in variants for k in FEATURE_STAGES) and len(next(iter(features.values()))) != 1997:
        unavailable.update({k: "Requires 1997-column MRI schema" for k in FEATURE_STAGES if k in variants})
        variants = tuple(k for k in variants if k not in unavailable)
    manifest = dict(
        cohort="internal",
        unavailable=unavailable,
        weights_sha256=cfg.model.weights_sha256,
        preprocessing=cfg.as_dict()["preprocessing"],
        synthetic=False,
        study=study.fingerprint,
        dependencies=implementation_hash(),
        code={f.name: file_hash(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
        descriptors={k: array_hash(x) for k, x in features.items()},
        variants=variants,
        primary="pact_hybrid" if variants == ROUTING_RUN else "pact",
        control="pact" if variants == ROUTING_RUN else "primary_only",
        routing=PARAMS if "pact_route" in variants else None,
        conventional_unimodal="logistic" if "mkd" in variants else None,
        reference="adapted_rank_transfer" if "rank_transfer" in variants else None,
        endpoint="AUROC",
        model_family="nested_kernel_routing" if variants == ROUTING_RUN else "adaptive_rbf_ranking",
        ranking_strength=STRENGTH,
        blend="3-fold paired/class stratified inner Brier" if "pact_hybrid" in variants else None,
        selection="Exploratory choice following internal sensitivity analysis 9c88d11371fd780a",
        permutations=SHUFFLES if "mkd" in variants else 0,
        transport_mass=cfg.experiments.transport_mass,
        max_edges=cfg.experiments.max_edges,
        epochs=EPOCHS,
        threshold=0.5,
        split=study.plan["hash"],
        pathways=study.names,
    )
    protocol = object_hash(manifest)
    base = cfg.path("results/pact") / protocol[:16]
    print(f"Run: {base}", flush=True)
    write_json(base / "protocol.json", dict(**manifest, protocol=protocol))
    write_json(base / "splits.json", study.plan)
    rows, paths, history = [], [], []
    for j, fold in enumerate(study.plan["folds"], 1):
        seed, i = fold["seed"], fold["fold"]
        body = get_fold(study, features, fold, base / "folds" / f"{seed}_{i}", protocol, variants)
        for method in variants:
            meta = body["info"][method]
            for pid, p in zip(fold["test"], body["scores"][method], strict=True):
                rows.append(
                    dict(
                        patient_id=pid,
                        seed=seed,
                        fold=i,
                        model=method,
                        threshold=0.5,
                        predicted_probability=p,
                        predicted_label=int(p >= 0.5),
                    )
                )
            for epoch, cls, rank, rel, total in meta["history"]:
                history.append(
                    dict(
                        seed=seed,
                        fold=i,
                        model=method,
                        epoch=epoch,
                        classification=cls,
                        ranking=rank,
                        relation=rel,
                        total=total,
                    )
                )
        meta = body["info"]["pact"]
        for k, name in enumerate(study.names):
            paths.append(
                dict(
                    seed=seed,
                    fold=i,
                    pathway=name,
                    active=meta["active"],
                    weight=meta["weights"][k],
                    r2=meta["r2"][k] if meta["supported"][k] else None,
                    matching_gain=meta["matching_gain"][k],
                    status=meta["transport"]["status"],
                )
            )
        route_status = (
            f" | routing {body['info']['pact_route']['active']}" if "pact_route" in variants else ""
        )
        print(
            f"Fold {j}/{len(study.plan['folds'])} | kernel transfer {meta['active']}{route_status}",
            flush=True,
        )
    summary = report(study, base, rows, paths, history, variants)
    if "pact_route" in variants:
        write_json(
            cfg.path("results/pact/latest_routing.json"),
            dict(
                run=base.name,
                workbook=str(base / "routing/routing.xlsx"),
                summary=file_hash(base / "summary.json"),
            ),
        )
    if "no_pilot" in variants:
        print(f"Ablation report: {base / 'ablation.xlsx'}", flush=True)
        write_json(
            cfg.path("results/pact/latest_ablation.json"),
            dict(
                run=base.name, workbook=str(base / "ablation.xlsx"), sha256=file_hash(base / "ablation.xlsx")
            ),
        )
    if "mkd" in variants:
        print(f"Internal report: {base / 'publication/internal.xlsx'}", flush=True)
        write_json(
            cfg.path("results/pact/completed.json"),
            dict(run=base.name, protocol=protocol, summary=file_hash(base / "summary.json")),
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--routing", action="store_true", help="PACT routing, matched MM-MoE, controls and PACT-Kernel"
    )
    parser.add_argument("--config", default="configs/pact.yaml")
    parser.add_argument(
        "--ablation", action="store_true", help="Include component ablations and negative controls"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include comparators, negative controls, robustness and publication reports",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan without opening patient files")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        variants = FULL if args.full else ABLATION_RUN if args.ablation else VARIANTS[:2]
        if args.routing:
            if args.full or args.ablation:
                parser.error("Use routing alone or evaluate-all")
            variants = ROUTING_RUN
        if args.dry_run:
            title = "PACT hybrid vs PACT-Kernel" if variants == ROUTING_RUN else f"PACT-Kernel λ={STRENGTH:g}"
            print(
                f"{title} | {cfg.experiments.folds * len(cfg.experiments.split_seeds)} folds | up to {EPOCHS} kernel iterations, {EPOCHS} neural epochs | {', '.join(variants)}"
            )
            if args.full:
                print(
                    "T02 MRI and RNA logistic baselines | T03 separate inference groups | T04 matched MRI and Rank Transfer | T05 signed ablations"
                )
                print(
                    f"Paired-only refits | paired exposure 0/10/25/50/75/100% | {SHUFFLES} within-class shuffles | T01-T08 (external pending)"
                )
            return
        torch.set_num_threads(2)
        with threadpool_limits(1, user_api="blas"):
            run(cfg, variants)
    except (PactError, OSError, ValueError, KeyError) as e:
        parser.exit(1, f"PACT failed: {e}\n")
