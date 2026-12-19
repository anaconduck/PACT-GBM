"""Bounded inner search, fixed-epoch outer refit, and matched controls."""

from copy import deepcopy
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pact_gbm.training.study import MAIN, ABL, youden
from pact_gbm.training.operating_point import inner_choice
from pact_gbm.exceptions import DataError, UnavailableError
from pact_gbm.utils.io import read_json, write_json
from pact_gbm.utils.hashing import object_hash
from pact_gbm.data.research_audit import csv

INTERNAL_MODELS = MAIN + ["adapted_mm_ef", "late_logits", "dense_attention"]


def internal_methods(core=False):
    return ["adapted_mm_moe", "pact_gbm"] if core else INTERNAL_MODELS + ABL


def trial_count(method, budget):
    return 1 if method in ABL + ["pact_gbm"] else budget


SPACE = {"lr": [0.0001, 0.0003, 0.001], "weight_decay": [0.0001, 0.001, 0.01], "dropout": [0.1, 0.2, 0.3]}
TRANSFER = {
    "lambda_pair": [0.05, 0.1, 0.2],
    "lambda_unpaired": [0.025, 0.05, 0.1],
    "transport_mass": [0.5, 0.75, 1.0],
    "ridge_alpha": [1.0, 10.0, 100.0],
}
FRACTIONS = [0, 0.10, 0.25, 0.5, 0.75, 1.0]


def configured(cfg, params):
    trial = deepcopy(cfg)
    for k, v in params.items():
        group = next(g for g in (trial.training, trial.model, trial.experiments) if hasattr(g, k))
        setattr(group, k, v)
    trial.validate()
    return trial


def candidates(space, budget, seed):
    from itertools import product

    grid = [dict(zip(space, x)) for x in product(*space.values())]
    if budget > len(grid):
        raise DataError("Search budget exceeds discrete search space")
    default = grid.pop(len(grid) // 2)
    return [default] + [grid[i] for i in np.random.default_rng(seed).permutation(len(grid))[: budget - 1]]


FEATURE_SETS = ("final", "multiscale", "multiscale_contrast")


def feature_candidates(cfg):
    if cfg.experiments.spatial_features:
        return ("multiscale_contrast", "spatial", "spatial_focus")
    return FEATURE_SETS


def selection_key(result, compare_features):
    if "calibration" in result:
        return -result["brier"], result["auroc"], result["balanced"]
    if compare_features:
        return result["balanced"], result["auroc"], -result["brier"]
    return result["auroc"], result["balanced"], -result["brier"]


def select(study, outer, method, base, options, path):
    results = []
    for params in options:
        cfg = configured(base, params)
        runs = [
            study.fit(
                cfg,
                method,
                outer["seed"],
                inner["fit"],
                inner["test"],
                path / object_hash(params)[:12] / str(inner["fold"]),
            )
            for inner in outer["inner"]
        ]
        if cfg.training.regularized:
            for r, cut in zip(runs, outer["inner"], strict=True):
                if (
                    r["fit"] != cut["fit"]
                    or r["val"] != cut["test"]
                    or r["trace_hash"] != object_hash(r["validation_trace"])
                ):
                    raise DataError("Invalid validation predictions or patient membership")
        ids = sum([r["val"] for r in runs], [])
        if sorted(ids) != outer["fit"]:
            raise DataError("Inner OOF coverage mismatch")
        p = np.concatenate([r["p"] for r in runs])
        y = study.y(ids)
        if cfg.training.regularized:
            p, choice = inner_choice(runs, y)
            h = 0.5
        else:
            choice = dict(epochs=int(np.median([r["selected"] for r in runs])))
            h = youden(y, p)
        results.append(
            dict(
                params=params,
                auroc=roc_auc_score(y, p),
                balanced=balanced_accuracy_score(y, p >= h),
                accuracy=float(((p >= h) == y).mean()),
                brier=np.mean((p - y) ** 2),
                threshold=h,
                **choice,
                jobs=[r["run"] for r in runs],
            )
        )
    best = max(results, key=lambda r: selection_key(r, base.experiments.compare_mri_features))
    write_json(path / "selection.json", dict(best=best, trials=results))
    return best


def records(study, f, m, r):
    return [
        dict(
            patient_id=i,
            cohort="TCGA",
            fold=f["fold"],
            seed=f["seed"],
            model=m,
            true_label=y,
            predicted_probability=p,
            predicted_label=int(p >= r["threshold"]),
            threshold=r["threshold"],
            run=r["run"],
            checkpoint_hash=r["checkpoint_hash"],
            config_hash=r["config_hash"],
            split_hash=study.plan["hash"],
            anchors=r["anchors"],
            active=r["active"],
        )
        for i, y, p in zip(f["test"], study.y(f["test"]), r["p"])
    ]


def directory(study):
    return study.root / "development" / study.fingerprint[:16]


def publish(study, path, rows):
    keys = {(r["seed"], r["patient_id"]) for r in rows}
    expected = {(s, i) for s in study.cfg.experiments.split_seeds for i in study.plan["ids"]}
    if len(keys) != len(rows) or keys != expected:
        raise DataError("Incomplete or repeated OOF predictions")
    csv(path, rows)


def development(study, models=MAIN, tune_only=False):
    cfg = study.cfg
    root = directory(study)
    if (root / "lock.json").exists():
        if all((root / "oof" / f"{m}.csv").is_file() for m in models):
            return
        raise DataError("Protocol locked")
    needed = set(models)
    if (set(ABL) - {"label_smoothing"}) & needed:
        needed.add(MAIN[3])
    if "label_smoothing" in needed:
        needed.add(MAIN[0])
    if MAIN[3] in needed:
        needed.add(MAIN[1])
    ordered = [
        m
        for m in MAIN + ABL + ["adapted_mm_ef", "adapted_mm_lf", "late_logits", "dense_attention"]
        if m in needed
    ]
    for m in ordered:
        rows = []
        for f in study.plan["folds"]:
            seed = f["seed"]
            outer = root / f"{seed}_{f['fold']}"
            path = outer / m
            if m == MAIN[3]:
                shared = read_json(outer / MAIN[1] / "selection.json")["best"]["params"]
                # The fixed protocol inherits the same optimizer as MM-MoE and keeps Eq. 7 fixed.
                if cfg.training.fixed_epochs:
                    options = [shared.copy()]
                else:
                    options = [{**shared, **p} for p in candidates(TRANSFER, cfg.experiments.budget, seed)]
            elif m in ABL:
                parent = MAIN[0] if m == "label_smoothing" else MAIN[3]
                if not (outer / parent / "selection.json").exists():
                    raise DataError("Train mandatory methods first")
                options = [read_json(outer / parent / "selection.json")["best"]["params"].copy()]
                if m == "no_unpaired_transfer":
                    options[0]["lambda_unpaired"] = 0.0
                if m == "no_true_pair_supervision":
                    options[0]["lambda_pair"] = 0.0
            elif cfg.experiments.compare_mri_features:
                options = [
                    dict(
                        feature_set=name,
                        lr=cfg.training.lr,
                        weight_decay=cfg.training.weight_decay,
                        dropout=cfg.model.dropout,
                    )
                    for name in feature_candidates(cfg)
                ]
            else:
                options = candidates(SPACE, cfg.experiments.budget, seed)
            if m not in ABL and not cfg.experiments.compare_mri_features:
                options[0] = {
                    k: next(
                        getattr(g, k) for g in (cfg.training, cfg.model, cfg.experiments) if hasattr(g, k)
                    )
                    if k not in SPACE or m != MAIN[3]
                    else v
                    for k, v in options[0].items()
                }
            selected = select(study, f, m, cfg, options, path)
            if not tune_only:
                r = study.fit(
                    configured(cfg, selected["params"]),
                    m,
                    seed,
                    f["fit"],
                    [],
                    path / "refit",
                    selected["epochs"],
                    f["test"],
                    selected["threshold"],
                    calibration=selected.get("calibration"),
                )
                rows += records(study, f, m, r)
            print("complete", m, outer.name, flush=True)
        if not tune_only:
            publish(study, root / "oof" / f"{m}.csv", rows)


def sensitivity(study, fractions, extra=False):
    root = directory(study) / "sensitivity"
    scenarios = [
        (f"a{fraction:.2f}_s{s}", m, dict(anchor_fraction=fraction, selection_seed=s))
        for fraction in fractions
        for s in study.cfg.experiments.seeds
        for m in [MAIN[1], MAIN[3], "within_class_gene_shuffle"]
    ]
    if extra:
        scenarios.extend((f"{k}_{v}", MAIN[3], {k: v}) for k, values in TRANSFER.items() for v in values)
        scenarios.extend(
            (f"masking_{v}", m, {"mask_probability": v}) for v in [0.0, 1.0] for m in [MAIN[1], MAIN[3]]
        )
    for scenario, m, params in scenarios:
        path = root / scenario / m
        actual = m
        if params.get("anchor_fraction") == 0:
            if m != MAIN[1]:
                write_json(
                    path / "status.json",
                    dict(
                        status="MM_MOE_FALLBACK" if m == MAIN[3] else "INSUFFICIENT_DATA",
                        reason="zero anchors",
                        params=params,
                    ),
                )
                continue
        rows = []
        try:
            for f in study.plan["folds"]:
                job = path / f"{f['seed']}_{f['fold']}"
                sel = select(study, f, actual, study.cfg, [params], job)
                r = study.fit(
                    configured(study.cfg, params),
                    actual,
                    f["seed"],
                    f["fit"],
                    [],
                    job / "refit",
                    sel["epochs"],
                    f["test"],
                    sel["threshold"],
                    calibration=sel.get("calibration"),
                )
                rows += records(study, f, m, r)
        except UnavailableError as exc:
            write_json(path / "status.json", dict(status="INSUFFICIENT_DATA", reason=str(exc), params=params))
            continue
        publish(study, path / "oof.csv", rows)
        write_json(path / "status.json", dict(status="COMPLETE", params=params))
        print("complete", scenario, m, flush=True)
