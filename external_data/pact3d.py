"""Exploratory PACT 3D. Fixed MRI probability fusion, no target-domain fitting."""

import argparse
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from pact_gbm.config import load_config
from pact_gbm.data.feature_cache import choose_device
from pact_gbm.data.research_audit import csv
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.exceptions import DataError, PactError
from pact_gbm.training.study import Study
from pact_gbm.utils.hashing import array_hash, file_hash, object_hash
from pact_gbm.utils.io import read_json, write_json, save_npz
from pact_transfer import external
from pact_transfer.experiment import descriptors
from pact_transfer.model import fit_partition

if __package__:
    from . import robust, volume, neighborhood3d, transfer
else:
    import neighborhood3d
    import transfer
    import robust
    import volume

original = robust.original
METHODS = ("robust", "volume", "uniform_3d", "pact_3d")
WIDTH = robust.BLOCKS[-1]
VOLUME_END = WIDTH + volume.WIDTH
LOCAL_METHODS = (*METHODS, "local_only", "uniform_local", "pact_3d_local")


def schema(width):
    if width == VOLUME_END:
        return METHODS
    if width == VOLUME_END + neighborhood3d.BLOCKS[-1]:
        return LOCAL_METHODS
    raise DataError("Unexpected PACT 3D input")


def fit(study, features, ids, held, seed, *, grouped=True, variant="pact", teacher_cache=None):
    excluded = {robust.site(i) for i in held} if grouped else set()
    donors = [i for i in study.plan["genes"] if robust.site(i) not in excluded]
    assert_disjoint(ids, held, donors)
    if excluded.intersection(map(robust.site, ids)) or any(
        study.records[i]["is_external"] for i in ids + held + donors
    ):
        raise DataError("Invalid held-site partition")
    if set(ids + held) != set(study.plan["ids"]):
        raise DataError("Incomplete internal split")
    paired = [i for i in ids if i in study.rna]
    keys = paired + donors
    bank = None
    if variant == "primary_only":
        keys = []
    else:
        values, valid = study.raw(keys)
        bank = (keys, np.where(valid, values, np.nan), study.y(keys))
    x = np.stack([features[i] for i in ids])
    y = study.y(ids)
    sites = np.array([robust.site(i) for i in ids])
    # Preserve the original RNA reliability, transport and classification pilot.
    _, meta = fit_partition(
        x[:, :WIDTH],
        y,
        ids,
        seed=seed,
        bank=bank,
        variant=transfer.VARIANTS.get(variant, variant),
        mass=study.cfg.experiments.transport_mass,
        max_edges=study.cfg.experiments.max_edges,
    )
    rows = np.flatnonzero(np.isin(ids, paired))
    additional = {}
    if variant in transfer.VARIANTS:
        cache = {} if teacher_cache is None else teacher_cache
        shuffled = variant == "gain_shuffle"
        rna = bank[1][: len(rows)]
        if shuffled:
            rna = rna[meta["permutation"][: len(rows)]]
        key = (tuple(ids), seed, array_hash(x), array_hash(y), array_hash(rows), array_hash(rna))
        if key not in cache:
            cache[key] = transfer.teach(x, y, rows, rna, ids, seed)
        meta, additional = transfer.prepare(meta, y, rows, cache[key], variant)
    pos, neg = (rows[y[rows] == c] for c in (1, 0))
    flat = dict(
        active=True,
        positive=pos,
        negative=neg,
        plan=np.ones((len(pos), len(neg))),
        sample_weight=meta["sample_weight"],
    )
    state = {}
    blocks = [("base", x[:, :WIDTH], robust.BLOCKS), ("volume", x[:, WIDTH:VOLUME_END], (0, 32, 96))]
    if schema(x.shape[1]) == LOCAL_METHODS:
        blocks.append(("local", x[:, VOLUME_END:], neighborhood3d.BLOCKS))
    terms_by_tag = [("pact", meta)]
    if variant == "pact":
        terms_by_tag.append(("uniform", flat))
    for tag, terms in terms_by_tag:
        for key, block, bounds in blocks:
            model = robust.fit(block, y, sites, terms, bounds)
            state.update({f"{tag}_{key}_{k}": v for k, v in model.items()})
    return state, dict(
        seed=seed,
        fit=ids,
        held=held,
        bank=keys,
        active=meta["active"],
        variant=variant,
        reliability=meta.get("weights"),
        transport_status=meta.get("transport", {}).get("status", "disabled"),
        **additional,
    )


def predict(x, state):
    if x.ndim != 2 or (schema(x.shape[1]) == LOCAL_METHODS) != ("pact_local_support" in state):
        raise DataError("Unexpected PACT 3D input")

    def score(tag, key, block):
        prefix = f"{tag}_{key}_"
        return robust.predict(block, {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)})

    a, b = x[:, :WIDTH], x[:, WIDTH:VOLUME_END]
    base = score("pact", "base", a)
    vol = score("pact", "volume", b)
    if "uniform_base_support" not in state:
        return (base + vol) / 2
    uniform = (score("uniform", "base", a) + score("uniform", "volume", b)) / 2
    previous = (base + vol) / 2
    scores = [base, vol, uniform, previous]
    if schema(x.shape[1]) == LOCAL_METHODS:
        local = score("pact", "local", x[:, VOLUME_END:])
        flat = score("uniform", "local", x[:, VOLUME_END:])
        scores.extend([local, (2 * uniform + flat) / 3, (2 * previous + local) / 3])
    return np.column_stack(scores)


def compare(y, scores, out):
    methods = LOCAL_METHODS if scores.shape[1] == len(LOCAL_METHODS) else METHODS
    suffix = "pact3d_local" if methods == LOCAL_METHODS else "pact3d"
    result = {}
    rows = []
    hit = (scores[:, -1] >= 0.5) == y
    for name, p in zip(methods, scores.T, strict=True):
        m = classification_metrics(y, p)
        result[name] = m
        ref = (p >= 0.5) == y
        rows.append(
            dict(
                model=name,
                correct=int(ref.sum()),
                **{
                    f"corrected_by_{suffix}": int((hit & ~ref).sum()),
                    f"newly_wrong_by_{suffix}": int((~hit & ref).sum()),
                },
                **m,
            )
        )
        print(
            f"{name} | {ref.sum()}/{len(y)} | accuracy {m['accuracy']:.2%} | AUROC {m['auroc']:.4f} | sensitivity {m['sensitivity']:.2%} | specificity {m['specificity']:.2%}"
        )
    csv(out, rows)
    return result


def train(study, features, seeds, out):
    ids = study.plan["ids"]
    groups = np.array(list(map(robust.site, ids)))
    cuts = []
    methods = schema(len(features[ids[0]]))
    oof = np.empty((len(ids), len(methods)))
    for site in np.unique(groups):
        mask = groups == site
        train_ids, held = ([ids[i] for i in np.flatnonzero(m)] for m in (~mask, mask))
        state, audit = fit(study, features, train_ids, held, seeds[0])
        oof[mask] = predict(np.stack([features[i] for i in held]), state)
        cuts.append(audit)
    print("TCGA | held-site validation")
    internal = compare(study.y(ids), oof, out / "held_site.csv")
    write_json(out / "held_site.json", dict(metrics=internal, cuts=cuts))
    models = []
    for seed in seeds:
        state, audit = fit(study, features, ids, [], seed)
        path = out / f"model_{seed}.npz"
        save_npz(path, **state)
        models.append(dict(**audit, sha256=file_hash(path)))
    return internal, models


def replay(out, models, x):
    scores = []
    for model in models:
        path = out / f"model_{model['seed']}.npz"
        if file_hash(path) != model["sha256"]:
            raise DataError("3D model checksum mismatch")
        with np.load(path, allow_pickle=False) as state:
            scores.append(predict(x, state))
    return np.mean(scores, axis=0)


def run(cfg, args):
    base, paths, _, training = original.frozen(cfg)
    seeds = cfg.experiments.split_seeds
    manifest = read_json(base / "protocol.json")
    methods = LOCAL_METHODS if args.local else METHODS
    primary = methods[-1]
    if args.dry_run:
        print(
            f"{primary} | verified {len(paths)} reference models | {len(seeds)} seeds | no extraction or fitting"
        )
        return
    study = Study(cfg, internal=True)
    if study.plan["hash"] != manifest["split"] or study.fingerprint != manifest["study"]:
        raise DataError("Internal study changed")
    base_features = descriptors(study)
    if {k: array_hash(x) for k, x in base_features.items()} != manifest["descriptors"]:
        raise DataError("Internal descriptors changed")
    ids = study.plan["ids"]
    extra = volume.extract(cfg, [study.records[i] for i in ids])
    if args.local:
        extra = np.column_stack([extra, neighborhood3d.extract(cfg, [study.records[i] for i in ids])])
    features = {i: np.r_[base_features[i], v] for i, v in zip(ids, extra, strict=True)}
    protocol = dict(
        reference=original.PROTOCOL,
        code=[file_hash(Path(f)) for f in (__file__, robust.__file__, original.__file__, volume.__file__)],
        threshold=0.5,
        exploratory=True,
        primary=primary,
        local_version=neighborhood3d.VERSION if args.local else None,
        weights=[1 / 3] * 3 if args.local else [0.5, 0.5],
        seeds=seeds,
        validation="leave-one-TCGA-TSS-out",
        internal_3d=array_hash(extra),
    )
    out = base / "pact3d" / object_hash(protocol)[:16]
    internal, models = train(study, features, seeds, out)
    write_json(out / "training.json", dict(protocol=protocol, models=models))
    print(out, flush=True)
    if args.internal_only:
        return
    records, hashes, root = external.audit(cfg)
    if training.intersection(r["patient_id"] for r in records):
        raise DataError("Overlapping external IDs")
    signature = object_hash([hashes, base.name, str(choose_device(cfg)), str(torch.__version__)])[:16]
    good, x, bad = external.features(cfg, records, hashes, root, cfg.path("artifacts/ucsf") / signature)
    if bad or len(good) != len(records):
        raise DataError("UCSF cohort changed since initial evaluation. Inspect QC exclusions.")
    extra = volume.extract(cfg, good, root, hashes)
    if args.local:
        extra = np.column_stack([extra, neighborhood3d.extract(cfg, good, root, hashes)])
    scores = replay(out, models, np.column_stack([x, extra]))
    target = out / "ucsf" / signature
    y = np.asarray([r["label"] for r in good])
    print("UCSF | exploratory evaluation")
    compare(y, scores, target / "comparison.csv")
    if args.local:
        from scipy.stats import binomtest

        old = (scores[:, methods.index("pact_3d")] >= 0.5) == y
        new = (scores[:, -1] >= 0.5) == y
        gained = int((new & ~old).sum())
        lost = int((old & ~new).sum())
        write_json(
            target / "change_vs_pact3d.json",
            dict(
                corrected=gained,
                newly_wrong=lost,
                delta_correct=gained - lost,
                delta_accuracy_pp=100 * (gained - lost) / len(y),
                exploratory_mcnemar_p=binomtest(gained, gained + lost).pvalue if gained + lost else 1.0,
            ),
        )
        print(f"vs PACT 3D | corrected {gained} | newly wrong {lost} | net {gained - lost:+d}")
    csv(
        target / "all_predictions.csv",
        dict(
            patient_id=[r["patient_id"] for r in good], label=y, **dict(zip(methods, scores.T, strict=True))
        ),
    )
    original.report(
        target,
        internal[primary],
        good,
        scores[:, -1],
        bad,
        dict(
            **protocol,
            cache=signature,
            revision=external.REV,
            models=len(models),
            external_3d=array_hash(extra),
        ),
        name="PACT 3D local (exploratory)" if args.local else "PACT 3D (exploratory)",
    )
    correct = int(((scores[:, -1] >= 0.5) == y).sum())
    goal = int(np.ceil(0.85 * len(y)))
    print(
        f"{primary} | target >=85% | {correct}/{len(y)} | required {goal} | {'met' if correct >= goal else 'not met'}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Add a third MRI branch for multi-scale center and surround contrasts",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--internal-only", action="store_true")
    args = parser.parse_args()
    try:
        torch.set_num_threads(2)
        with threadpool_limits(1, user_api="blas"):
            run(load_config("configs/pact.yaml"), args)
    except (PactError, ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"PACT 3D: {exc}\n")
