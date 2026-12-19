"""One two-branch PACT protocol for internal OOF and external evaluation."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from pact_gbm.config import load_config
from pact_gbm.data.feature_cache import choose_device
from pact_gbm.data.research_audit import csv
from pact_gbm.evaluation.manuscript import bootstrap, wilson
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.exceptions import DataError, PactError
from pact_gbm.training.study import Study
from pact_gbm.utils.hashing import array_hash, file_hash, object_hash
from pact_gbm.utils.io import read_json, write_json, save_npz, atomic_path
from pact_transfer import external, baselines
from pact_transfer.experiment import descriptors
from pact_transfer.publication import comparisons, curves, confusion_panel

if __package__:
    from . import pact3d as p
else:
    import pact3d as p

ABLATIONS = {
    "mri_only": "primary_only",
    "no_residual": "no_residual",
    "no_reliability": "uniform",
    "full_ot": "full_ot",
    "shuffle": "shuffle",
    "independent": "independent",
}
COMPARATORS = ("ef", "lf", "moe", "paired_kd", "mkd")
PRIMARY = p.transfer.PRIMARY
ABLATIONS.update({name: name for name in p.transfer.VARIANTS})
METHODS = (*p.METHODS, *ABLATIONS, *COMPARATORS, "gain_base", "gain_volume")


def fit_models(study, features, train, test, seed, epochs=200):
    state, audit = p.fit(study, features, train, test, seed, grouped=False)
    models = {"pact": state}
    details = {"pact": audit}
    teacher_cache = {}
    for name, variant in ABLATIONS.items():
        models[name], details[name] = p.fit(
            study, features, train, test, seed, grouped=False, variant=variant, teacher_cache=teacher_cache
        )
    x = np.stack([features[i] for i in train])
    keys = audit["bank"]
    z, valid = study.raw(keys)
    bank = (keys, np.where(valid, z, np.nan), study.y(keys))
    for name in COMPARATORS:
        models[name], info = baselines.fit_baseline(
            x, study.y(train), train, bank=bank, seed=seed, variant=name, epochs=epochs
        )
        details[name] = dict(
            fit=train, held=test, bank=info.get("bank", keys), teacher_cuts=info.get("teacher_cuts", [])
        )
    return models, details


def infer(models, x):
    result = dict(zip(p.METHODS, p.predict(x, models["pact"]).T, strict=True))
    for name in ABLATIONS:
        result[name] = p.predict(x, models[name])
    for branch, block in (("base", x[:, : p.WIDTH]), ("volume", x[:, p.WIDTH :])):
        prefix = f"pact_{branch}_"
        state = {k[len(prefix) :]: v for k, v in models[PRIMARY].items() if k.startswith(prefix)}
        result["gain_" + branch] = p.robust.predict(block, state)
    for name in COMPARATORS:
        result[name] = baselines.predict(name, x, models[name])
    scores = np.column_stack([result[k] for k in METHODS])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise DataError("Invalid probabilities")
    return scores


def cross_validate(study, features, seeds, out, epochs=200):
    ids = study.plan["ids"]
    positions = {pid: i for i, pid in enumerate(ids)}
    if (
        len(positions) != len(ids)
        or len(set(seeds)) != len(seeds)
        or set(seeds) != {f["seed"] for f in study.plan["folds"]}
    ):
        raise DataError("Invalid patient or seed plan")
    predictions = []
    audits = []
    rows = []
    per_seed = []
    y = study.y(ids)
    for seed in seeds:
        oof = np.full((len(ids), len(METHODS)), np.nan)
        folds = [f for f in study.plan["folds"] if f["seed"] == seed]
        if len(folds) != study.cfg.experiments.folds or len({f["fold"] for f in folds}) != len(folds):
            raise DataError("Incomplete folds")
        for f in folds:
            test = f["test"]
            ix = [positions[k] for k in test]
            if not ix or np.isfinite(oof[ix]).any():
                raise DataError("Duplicate or empty OOF fold")
            models, details = fit_models(study, features, f["fit"], test, seed, epochs)
            oof[ix] = infer(models, np.stack([features[i] for i in test]))
            audits.append(dict(seed=seed, fold=f["fold"], methods=details))
            for i in ix:
                rows.append(
                    dict(
                        patient_id=ids[i],
                        label=y[i],
                        seed=seed,
                        fold=f["fold"],
                        **dict(zip(METHODS, oof[i], strict=True)),
                    )
                )
            print(f"TCGA seed {seed} fold {f['fold'] + 1}/{len(folds)}", flush=True)
        if not np.isfinite(oof).all():
            raise DataError("Missing OOF patients")
        predictions.append(oof)
        for name, prob in zip(METHODS, oof.T, strict=True):
            per_seed.append(dict(seed=seed, model=name, **classification_metrics(y, prob)))
    csv(out / "oof.csv", rows)
    csv(out / "per_seed.csv", per_seed)
    diagnostics = []
    for cut in audits:
        for name in p.transfer.VARIANTS:
            info = cut["methods"][name]
            diagnostics.append(
                dict(
                    seed=cut["seed"],
                    fold=cut["fold"],
                    model=name,
                    **{
                        k: info[k]
                        for k in (
                            "mean_gate",
                            "retained",
                            "rank_strength",
                            "kd_mass",
                            "transfer_active",
                            "transport_status",
                        )
                    },
                )
            )
    csv(out / "transfer.csv", diagnostics)
    write_json(out / "partitions.json", audits)
    return np.mean(predictions, axis=0)


def freeze(study, features, seeds, out, epochs=200):
    records = []
    for seed in seeds:
        models, audit = fit_models(study, features, study.plan["ids"], [], seed, epochs)
        path = out / f"seed_{seed}.npz"
        save_npz(path, **{name + "__" + k: v for name, state in models.items() for k, v in state.items()})
        records.append(dict(seed=seed, sha256=file_hash(path), audit=audit))
    write_json(out / "models.json", records)
    return records


def replay(out, records, x):
    values = []
    for rec in records:
        path = out / f"seed_{rec['seed']}.npz"
        if file_hash(path) != rec["sha256"]:
            raise DataError("Frozen model checksum mismatch")
        states = {}
        with np.load(path, allow_pickle=False) as arrays:
            for field in arrays.files:
                name, k = field.split("__", 1)
                states.setdefault(name, {})[k] = arrays[field]
        values.append(infer(states, x))
    return np.mean(values, axis=0)


def report(out, ids, y, scores, title):
    frames = {}
    rows = []
    for name, prob in zip(METHODS, scores.T, strict=True):
        m = classification_metrics(y, prob)
        correct = m["tp"] + m["tn"]
        lo, hi = wilson(correct, len(y))
        a, b = np.quantile(bootstrap(y, prob, 2000), [0.025, 0.975])
        rows.append(
            dict(
                model=name, correct=correct, accuracy_low=lo, accuracy_high=hi, auroc_low=a, auroc_high=b, **m
            )
        )
        frames[name] = pd.DataFrame(dict(y=y, p=prob, decision=(prob >= 0.5).astype(int)), index=ids)
        if name in (PRIMARY, "pact_3d", "mri_only"):
            print(
                f"{title} | {name} {correct}/{len(y)} | accuracy {m['accuracy']:.2%} | AUROC {m['auroc']:.4f}",
                flush=True,
            )
    csv(out / "predictions.csv", dict(patient_id=ids, label=y, **dict(zip(METHODS, scores.T, strict=True))))
    results = pd.DataFrame(rows)
    results["rank_accuracy"] = results.correct.rank(ascending=False, method="min").astype(int)
    results["rank_auroc"] = results.auroc.rank(ascending=False, method="min").astype(int)
    stats = comparisons(frames, reference=PRIMARY)
    csv(out / "results.csv", results)
    csv(out / "statistics.csv", stats)
    curves(out, frames, title)
    confusion_panel(out, frames)
    return results, stats


def run(cfg, args):
    base, _, _, training = p.original.frozen(cfg)
    seeds = cfg.experiments.split_seeds
    if cfg.experiments.folds != 5 or len(seeds) != 5:
        raise DataError("Expected 5 folds and 5 seeds")
    if args.dry_run:
        print(
            f"{PRIMARY} | 5 folds x 5 seeds | {len(METHODS)} methods | TCGA only"
            if args.internal_only
            else f"{PRIMARY} | 5 folds x 5 seeds | {len(METHODS)} methods | TCGA full refit x 5 -> UCSF"
        )
        return
    study = Study(cfg, internal=True)
    manifest = read_json(base / "protocol.json")
    if study.plan["hash"] != manifest["split"] or study.fingerprint != manifest["study"]:
        raise DataError("Internal study changed")
    ids = study.plan["ids"]
    raw = descriptors(study)
    if {k: array_hash(x) for k, x in raw.items()} != manifest["descriptors"]:
        raise DataError("Internal descriptors changed")
    extra = p.volume.extract(cfg, [study.records[i] for i in ids])
    data = {k: np.r_[raw[k], v] for k, v in zip(ids, extra, strict=True)}
    protocol = dict(
        reference=p.original.PROTOCOL,
        code=[
            file_hash(Path(f))
            for f in (
                __file__,
                p.__file__,
                p.robust.__file__,
                p.volume.__file__,
                p.original.__file__,
                p.transfer.__file__,
            )
        ],
        split=study.plan["hash"],
        seeds=seeds,
        threshold=0.5,
        weights=[0.5, 0.5],
        strength=4,
        epochs=200,
        methods=METHODS,
        primary=PRIMARY,
        transfer=p.transfer.PARAMS,
        targets=dict(internal=0.89, external=0.85),
        exploratory=True,
        internal_3d=array_hash(extra),
        internal_only=args.internal_only,
    )
    out = base / "unified" / object_hash(protocol)[:16]
    write_json(out / "protocol.json", protocol)
    print(out, flush=True)
    scores = cross_validate(study, data, seeds, out)
    internal, stats = report(out / "internal", ids, study.y(ids), scores, "TCGA stratified OOF")
    tables = dict(
        internal=internal,
        internal_stats=stats,
        per_seed=pd.read_csv(out / "per_seed.csv"),
        transfer=pd.read_csv(out / "transfer.csv"),
    )
    mask = np.array([i in study.rna for i in ids])
    subids = [i for i in ids if i in study.rna]
    paired_metrics, paired_stats = report(
        out / "paired", subids, study.y(subids), scores[mask], "TCGA paired subset OOF"
    )
    tables.update(paired=paired_metrics, paired_stats=paired_stats)
    if not args.internal_only:
        frozen = freeze(study, data, seeds, out)
        records, hashes, root = external.audit(cfg)
        if training.intersection(r["patient_id"] for r in records):
            raise DataError("Overlapping external IDs")
        key = object_hash([hashes, base.name, str(choose_device(cfg)), str(torch.__version__)])[:16]
        good, x, bad = external.features(cfg, records, hashes, root, cfg.path("artifacts/ucsf") / key)
        if bad or len(good) != 494:
            raise DataError("UCSF cohort changed")
        z = p.volume.extract(cfg, good, root, hashes)
        scores = replay(out, frozen, np.column_stack([x, z]))
        ext_ids = [r["patient_id"] for r in good]
        y = np.asarray([r["label"] for r in good])
        ext, stats = report(out / "external", ext_ids, y, scores, "UCSF exploratory")
        cols = [
            "model",
            "n",
            "rank_accuracy",
            "rank_auroc",
            "correct",
            "accuracy",
            "auroc",
            "sensitivity",
            "specificity",
            "balanced_accuracy",
            "auprc",
            "macro_f1",
            "brier",
        ]
        paired = internal[cols].merge(
            ext[cols], on="model", suffixes=("_internal", "_external"), validate="1:1"
        )
        paired["delta_auroc"] = paired.auroc_external - paired.auroc_internal
        tables = dict(comparison=paired, **tables, external=ext, external_stats=stats)
        write_json(
            out / "external/provenance.json",
            dict(
                source=external.SOURCE,
                revision=external.REV,
                cache=key,
                features=array_hash(z),
                models=file_hash(out / "models.json"),
            ),
        )
    save_results(out, tables, protocol["targets"])


def save_results(out, tables, targets):
    goals = []
    for cohort, threshold in targets.items():
        if cohort not in tables:
            continue
        frame = tables[cohort]
        row = frame.set_index("model").loc[PRIMARY]
        needed = int(np.ceil(threshold * row.n))
        best = frame[frame.correct == frame.correct.max()].model.tolist()
        goals.append(
            dict(
                cohort=cohort,
                model=PRIMARY,
                correct=int(row.correct),
                n=int(row.n),
                required=needed,
                achieved=bool(row.correct >= needed),
                accuracy_rank=int(row.rank_accuracy),
                leaders=", ".join(best),
                unique_best=best == [PRIMARY],
                auroc_rank=int(row.rank_auroc),
            )
        )
        print(
            f"{cohort} | {PRIMARY} {row.correct}/{row.n} | need {needed} | accuracy leaders {', '.join(best)}"
        )
    write_json(out / "targets.json", goals)
    workbook(out, dict(targets=pd.DataFrame(goals), **tables))


def workbook(out, tables):
    with atomic_path(out / "unified.xlsx") as tmp:
        with tmp.open("wb") as fp, pd.ExcelWriter(fp, engine="openpyxl") as book:
            for name, df in tables.items():
                df.to_excel(book, sheet_name=name, index=False)
    print(out / "unified.xlsx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--internal-only", action="store_true")
    args = parser.parse_args()
    try:
        torch.set_num_threads(2)
        with threadpool_limits(1, user_api="blas"):
            run(load_config("configs/pact.yaml"), args)
    except (PactError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"PACT 3D: {exc}\n")
