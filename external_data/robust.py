"""Exploratory MRI-only PACT with site-aware training and held-site validation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.distance import cdist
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
from pact_transfer.kernel import weighted_objective
from pact_transfer.model import fit_partition, predict_primary

if __package__:
    from . import evaluate as original
else:
    import evaluate as original

BLOCKS = (0, 896, 1280, 1700, 1997)


def site(pid):
    parts = pid.split("-")
    if len(parts) != 3 or parts[0] != "TCGA" or len(parts[1]) != 2:
        raise DataError("Expected canonical TCGA barcode")
    return parts[1]


def transform(x, s):
    if x.ndim != 2 or x.shape[1] != len(s["median"]) or not np.isfinite(x).all():
        raise DataError("Invalid MRI descriptors")
    z = np.tanh((x - s["median"]) / s["spread"] / 2) * s["weight"]
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-10)


def geometry(x, y, sites, blocks=BLOCKS):
    """Penalize within-diagnosis variation of site means using training rows only."""
    if blocks[0] != 0 or blocks[-1] != x.shape[1] or not np.all(np.diff(blocks) > 0):
        raise DataError("Wrong descriptor layout")
    med = np.median(x, axis=0)
    spread = np.maximum(1.4826 * np.median(abs(x - med), axis=0), 0.25 * x.std(0)).clip(min=1e-6)
    v = np.tanh((x - med) / spread / 2)
    between = np.zeros(x.shape[1])
    total = np.zeros_like(between)
    for label in (0, 1):
        ix = y == label
        centered = v[ix] - v[ix].mean(0)
        total += (centered**2).sum(0)
        for group in np.unique(sites[ix]):
            sub = centered[sites[ix] == group]
            between += len(sub) ** 2 / (len(sub) + 5) * sub.mean(0) ** 2
    w = 1 / (1 + 4 * between / total.clip(min=1e-10))
    for a, b in zip(blocks[:-1], blocks[1:], strict=True):
        w[a:b] /= np.sqrt((v[:, a:b] ** 2).sum(1).mean().clip(min=1e-10))
    return dict(median=med, spread=spread, weight=w)


def similarity(a, b):
    return 0.5 * (a @ b.T + np.exp(-0.5 * cdist(a, b, "sqeuclidean")))


def predict(x, state):
    z = transform(x, state)
    return expit(similarity(z, state["support"]) @ state["dual"] + state["bias"])


def fit(x, y, sites, meta, blocks=BLOCKS):
    state = geometry(x, y, sites, blocks)
    z = transform(x, state)
    val, vec = np.linalg.eigh(similarity(z, z))
    keep = val > 1e-10
    root = np.sqrt(val[keep])
    design = vec[:, keep] * root
    edges = None
    if meta["active"]:
        plan = np.asarray(meta["plan"])
        edges = (np.asarray(meta["positive"]), np.asarray(meta["negative"]), plan / plan.sum())
    fn = weighted_objective
    extra = ()
    if "kd_weight" in meta and np.any(meta["kd_weight"]):
        if __package__:
            from .transfer import objective
        else:
            from transfer import objective
        fn = objective
        extra = (meta["kd_weight"], meta["kd_target"])
    solution = minimize(
        fn,
        np.zeros(1 + len(root)),
        args=(design, y, edges, meta.get("strength", 4.0), np.asarray(meta["sample_weight"]), *extra),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-11},
    )
    if not solution.success or not np.isfinite(solution.x).all():
        raise DataError("Robust kernel did not converge")
    state.update(support=z, dual=(vec[:, keep] / root) @ solution.x[1:], bias=solution.x[0])
    return state


def partition(study, features, ids, held, seed):
    blocked = {site(i) for i in held}
    donors = [i for i in study.plan["genes"] if site(i) not in blocked]
    assert_disjoint(ids, held, donors)
    if blocked.intersection(map(site, ids)) or any(
        study.records[i]["is_external"] for i in ids + held + donors
    ):
        raise DataError("Invalid held-site split")
    keys = [i for i in ids if i in study.rna] + donors
    values, valid = study.raw(keys)
    x = np.stack([features[i] for i in ids])
    y = study.y(ids)
    baseline, meta = fit_partition(
        x,
        y,
        ids,
        seed=seed,
        bank=(keys, np.where(valid, values, np.nan), study.y(keys)),
        mass=study.cfg.experiments.transport_mass,
        max_edges=study.cfg.experiments.max_edges,
    )
    state = fit(x, y, np.array(list(map(site, ids))), meta)
    return baseline, state, dict(fit=ids, held=held, bank=keys, seed=seed, active=meta["active"])


def develop(study, features, out, seeds):
    ids = study.plan["ids"]
    groups = np.array(list(map(site, ids)))
    scores = np.empty((2, len(ids)))
    cuts = []
    for group in np.unique(groups):
        mask = groups == group
        train, held = ([pid for pid, ok in zip(ids, m, strict=True) if ok] for m in (~mask, mask))
        base, state, audit = partition(study, features, train, held, seeds[0])
        probe = np.stack([features[i] for i in held])
        scores[:, mask] = np.stack([predict_primary(probe, base), predict(probe, state)])
        cuts.append(audit)
    y = study.y(ids)
    metrics = {k: classification_metrics(y, p) for k, p in zip(("original", "robust"), scores, strict=True)}
    write_json(out / "held_site.json", dict(cuts=cuts, metrics=metrics))
    csv(
        out / "held_site.csv",
        dict(patient_id=ids, site=groups, label=y, original=scores[0], robust=scores[1]),
    )
    for k, m in metrics.items():
        print(f"TCGA held-site {k} | accuracy {m['accuracy']:.2%} | AUROC {m['auroc']:.4f}", flush=True)
    models = []
    for seed in seeds:
        base, state, audit = partition(study, features, ids, [], seed)
        reference = out / f"reference_{seed}.npz"
        save_npz(reference, **base)
        path = out / f"kernel_{seed}.npz"
        save_npz(path, **state)
        models.append(dict(**audit, sha256=file_hash(path), reference_hash=file_hash(reference)))
    return metrics["robust"], models


def run(cfg, dry_run, internal_only):
    base, paths, _, training = original.frozen(cfg)
    manifest = read_json(base / "protocol.json")
    seeds = cfg.experiments.split_seeds
    device = str(choose_device(cfg))
    if dry_run:
        print(
            f"Verified {len(paths)} reference checkpoints | {len(seeds)} full TCGA fits | {device} | no training or inference"
        )
        return
    study = Study(cfg, internal=True)
    if study.plan["hash"] != manifest["split"] or study.fingerprint != manifest["study"]:
        raise DataError("Internal study changed")
    features = descriptors(study)
    if {k: array_hash(x) for k, x in features.items()} != manifest["descriptors"]:
        raise DataError("Internal descriptors changed")
    protocol = dict(
        reference=original.PROTOCOL,
        source=file_hash(Path(__file__)),
        evaluator=file_hash(Path(original.__file__)),
        exploratory=True,
        threshold=0.5,
        seeds=seeds,
        blocks=BLOCKS,
        internal_validation="leave-one-TCGA-TSS-out",
    )
    out = base / "robust" / object_hash(protocol)[:16]
    internal, models = develop(study, features, out, seeds)
    write_json(out / "training.json", dict(protocol=protocol, models=models))
    print(out, flush=True)
    if internal_only:
        return
    records, hashes, root = external.audit(cfg)
    if training.intersection(r["patient_id"] for r in records):
        raise DataError("Overlapping external IDs")
    signature = object_hash([hashes, base.name, device, str(torch.__version__)])[:16]
    good, x, bad = external.features(cfg, records, hashes, root, cfg.path("artifacts/ucsf") / signature)
    scores = []
    matched = []
    for model in models:
        reference = out / f"reference_{model['seed']}.npz"
        if file_hash(reference) != model["reference_hash"]:
            raise DataError("Changed reference model")
        with np.load(reference, allow_pickle=False) as state:
            matched.append(predict_primary(x, state))
        path = out / f"kernel_{model['seed']}.npz"
        if file_hash(path) != model["sha256"]:
            raise DataError("Changed fitted model")
        with np.load(path, allow_pickle=False) as state:
            scores.append(predict(x, state))
    p = np.mean(scores, axis=0)
    ref = original.ensemble(paths, x)
    target = out / "ucsf" / signature
    original.report(
        target,
        internal,
        good,
        p,
        bad,
        dict(**protocol, revision=external.REV, cache=signature, models=len(models)),
        name="PACT robust (exploratory)",
    )
    y = np.array([r["label"] for r in good])
    rows = []
    for k, prob in (("frozen", ref), ("robust", p), ("matched_original", np.mean(matched, axis=0))):
        m = classification_metrics(y, prob)
        rows.append(dict(model=k, correct=m["tp"] + m["tn"], **m))
        print(
            f"{k} | correct {rows[-1]['correct']}/{len(y)} | accuracy {m['accuracy']:.2%} | AUROC {m['auroc']:.4f} | specificity {m['specificity']:.2%}"
        )
    csv(target / "comparison.csv", rows)
    print(
        f"Same patients | frozen {rows[0]['correct']} | robust {rows[1]['correct']} | goal {int(np.ceil(0.88 * len(y)))} / {len(y)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--internal-only", action="store_true")
    args = parser.parse_args()
    try:
        torch.set_num_threads(2)
        with threadpool_limits(1, user_api="blas"):
            run(load_config("configs/pact.yaml"), args.dry_run, args.internal_only)
    except (PactError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"PACT: {exc}\n")


if __name__ == "__main__":
    main()
