"""MRI-only PACT combining separately fitted views using internal cross-fitting."""

from pathlib import Path
import argparse

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from pact_gbm.exceptions import DataError, PactError
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.data.research_audit import csv
from pact_gbm.data.feature_cache import choose_device
from pact_gbm.config import load_config
from pact_gbm.training.study import Study
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.utils.hashing import array_hash, file_hash, object_hash
from pact_gbm.utils.io import read_json, write_json, save_npz
from pact_transfer.experiment import descriptors
from pact_transfer.model import fit_partition, predict_primary
from pact_transfer import external

if __package__:
    from . import robust
else:
    import robust

original = robust.original
VIEWS = ("original", "robust", "deep", "spatial", "focal", "context")
RIDGE = 1.0


def views(x):
    if x.ndim != 2 or x.shape[1] != robust.BLOCKS[-1] or not np.isfinite(x).all():
        raise DataError("Expected finite 1997-column descriptors")
    yield x
    yield x
    for a, b in zip(robust.BLOCKS[:-1], robust.BLOCKS[1:], strict=True):
        yield x[:, a:b]


def fit_views(study, features, ids, held, donors, seed):
    assert_disjoint(ids, held, donors)
    if any(study.records[k]["is_external"] for k in ids + held + donors):
        raise DataError("External record in internal fitting")
    keys = [i for i in ids if i in study.rna] + donors
    values, valid = study.raw(keys)
    x = np.stack([features[i] for i in ids])
    y = study.y(ids)
    sites = np.array([robust.site(i) for i in ids])
    base, meta = fit_partition(
        x,
        y,
        ids,
        seed=seed,
        bank=(keys, np.where(valid, values, np.nan), study.y(keys)),
        mass=study.cfg.experiments.transport_mass,
        max_edges=study.cfg.experiments.max_edges,
    )
    state = {}
    for name, v in zip(VIEWS, views(x), strict=True):
        if name == "original":
            model = base
        else:
            blocks = robust.BLOCKS if name == "robust" else (0, v.shape[1])
            model = robust.fit(v, y, sites, meta, blocks)
        state.update({name + "_" + k: t for k, t in model.items()})
    return state, dict(fit=ids, held=held, bank=keys, active=meta["active"])


def margins(x, state):
    values = []
    for name, v in zip(VIEWS, views(x), strict=True):
        prefix = name + "_"
        sub = {key[len(prefix) :]: state[key] for key in state if key.startswith(prefix)}
        fn = predict_primary if name == "original" else robust.predict
        values.append(logit(fn(v, sub).clip(1e-6, 1 - 1e-6)))
    return np.column_stack(values)


def site_contrasts(a, y, groups):
    """Each mixed TSS gets equal total mass regardless of pair count."""
    differences = []
    weights = []
    for group in np.unique(groups):
        pos = a[(groups == group) & (y == 1)]
        neg = a[(groups == group) & (y == 0)]
        if len(pos) and len(neg):
            delta = (pos[:, None, :] - neg[None, :, :]).reshape(-1, a.shape[1])
            differences.append(delta)
            weights.append(np.full(len(delta), 1 / len(delta)))
    if not differences:
        return np.empty((0, a.shape[1])), np.empty(0)
    return np.vstack(differences), np.concatenate(weights) * len(y) / len(weights)


def calibrate(a, y, groups=None):
    """Positive slopes, penalized towards the unmodified robust model."""
    if a.shape != (len(y), len(VIEWS)) or not np.isfinite(a).all() or set(y) != {0, 1}:
        raise DataError("Invalid calibration rows")
    prior = np.zeros(len(VIEWS) + 1)
    prior[1 + VIEWS.index("robust")] = 1.0

    if groups is None:
        groups = np.arange(len(y))
    delta, q = site_contrasts(a, y, groups)

    def objective(theta):
        f = theta[0] + a @ theta[1:]
        residual = expit(f) - y
        d = theta - prior
        gaps = delta @ theta[1:]
        value = np.logaddexp(0, (1 - 2 * y.astype(float)) * f).sum() + RIDGE * (d @ d) / 2
        grad = np.r_[residual.sum(), a.T @ residual] + RIDGE * d
        # Pairwise ranking within the same held-out site removes its common intercept.
        value += q @ np.logaddexp(0, -gaps)
        grad[1:] -= delta.T @ (q * expit(-gaps))
        return value, grad

    result = minimize(
        objective, prior, jac=True, method="L-BFGS-B", bounds=[(None, None)] + [(0, None)] * len(VIEWS)
    )
    if not result.success or not np.isfinite(result.x).all():
        raise DataError("Calibration failed")
    return result.x


def fit_stack(study, features, ids, held, seed):
    blocked = set(map(robust.site, held))
    if blocked.intersection(map(robust.site, ids)):
        raise DataError("Held site in training")
    donors = [k for k in study.plan["genes"] if robust.site(k) not in blocked]
    paired = np.array([i in study.rna for i in ids])
    y = study.y(ids)
    groups = np.array([robust.site(i) for i in ids])
    a = np.empty((len(ids), len(VIEWS)))
    cuts = []
    for group in np.unique(groups):
        mask = groups == group
        if np.bincount(y[paired & ~mask], minlength=2).min() < 6:
            raise DataError("Insufficient paired support after holding out both TCGA sites")
        train, probe = ([ids[i] for i in np.flatnonzero(m)] for m in (~mask, mask))
        eligible = [k for k in donors if robust.site(k) != group]
        inner, audit = fit_views(study, features, train, probe, eligible, seed)
        a[mask] = margins(np.stack([features[i] for i in probe]), inner)
        cuts.append(audit)
    theta = calibrate(a, y, groups)
    state, audit = fit_views(study, features, ids, held, donors, seed)
    state["theta"] = theta
    return state, dict(
        **audit, seed=seed, inner=cuts, intercept=theta[0], slopes=dict(zip(VIEWS, theta[1:], strict=True))
    )


def predict(x, state):
    a = margins(x, state)
    theta = state["theta"]
    return np.column_stack((expit(a[:, 1]), expit(theta[0] + a @ theta[1:])))


def train(study, features, seeds, out):
    ids = study.plan["ids"]
    sites = np.array(list(map(robust.site, ids)))
    pred = np.empty((len(ids), 2))
    cuts = []
    for site in np.unique(sites):
        mask = sites == site
        train_ids, held = ([ids[i] for i in np.flatnonzero(m)] for m in (~mask, mask))
        state, audit = fit_stack(study, features, train_ids, held, seeds[0])
        pred[mask] = predict(np.stack([features[i] for i in held]), state)
        cuts.append(audit)
        print(f"TCGA held-site {len(cuts)}/{len(np.unique(sites))}", flush=True)
    y = study.y(ids)
    metrics = {k: classification_metrics(y, p) for k, p in zip(("robust", "multiview"), pred.T, strict=True)}
    write_json(out / "held_site.json", dict(cuts=cuts, metrics=metrics))
    csv(out / "held_site.csv", dict(patient_id=ids, label=y, robust=pred[:, 0], multiview=pred[:, 1]))
    for name, m in metrics.items():
        print(f"TCGA {name} | accuracy {m['accuracy']:.2%} | AUROC {m['auroc']:.4f}")
    models = []
    for seed in seeds:
        state, audit = fit_stack(study, features, ids, [], seed)
        path = out / f"model_{seed}.npz"
        save_npz(path, **state)
        models.append(dict(**audit, sha256=file_hash(path)))
    return metrics, models


def ensemble(out, models, x):
    scores = []
    for model in models:
        path = out / f"model_{model['seed']}.npz"
        if file_hash(path) != model["sha256"]:
            raise DataError("Changed MRI export")
        with np.load(path, allow_pickle=False) as state:
            scores.append(predict(x, state))
    return np.mean(scores, axis=0)


def run(cfg, args):
    base, paths, _, training = original.frozen(cfg)
    seeds = cfg.experiments.split_seeds
    manifest = read_json(base / "protocol.json")
    if args.dry_run:
        print(f"Verified {len(paths)} references | {len(seeds)} seeds | {len(VIEWS)} MRI views | no fitting")
        return
    study = Study(cfg, internal=True)
    if study.plan["hash"] != manifest["split"] or study.fingerprint != manifest["study"]:
        raise DataError("Internal study changed")
    features = descriptors(study)
    if {k: array_hash(x) for k, x in features.items()} != manifest["descriptors"]:
        raise DataError("Internal descriptors changed")
    protocol = dict(
        reference=original.PROTOCOL,
        code=[file_hash(Path(f)) for f in (__file__, robust.__file__, original.__file__)],
        threshold=0.5,
        exploratory=True,
        views=VIEWS,
        ridge=RIDGE,
        seeds=seeds,
        inner="leave-one-TCGA-TSS-out",
        calibration="nonnegative logistic plus equal-site within-TSS ranking",
        validation="leave-one-TCGA-TSS-out",
    )
    out = base / "multiview" / object_hash(protocol)[:16]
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
    baseline, p = ensemble(out, models, x).T
    target = out / "ucsf" / signature
    original.report(
        target,
        internal["multiview"],
        good,
        p,
        bad,
        dict(**protocol, cache=signature, revision=external.REV),
        name="PACT multiview (exploratory)",
    )
    y = np.asarray([r["label"] for r in good])
    rows = []
    for name, score in (("robust", baseline), ("multiview", p)):
        m = classification_metrics(y, score)
        rows.append(dict(model=name, correct=m["tp"] + m["tn"], **m))
        print(
            f"{name} | {rows[-1]['correct']}/{len(y)} | accuracy {m['accuracy']:.2%} | AUROC {m['auroc']:.4f} | sensitivity {m['sensitivity']:.2%} | specificity {m['specificity']:.2%}"
        )
    csv(target / "comparison.csv", rows)
    hit = (p >= 0.5) == y
    old = (baseline >= 0.5) == y
    changes = dict(
        corrected=int((hit & ~old).sum()),
        newly_wrong=int((old & ~hit).sum()),
        target=int(np.ceil(0.85 * len(y))),
        correct=int(hit.sum()),
        patients=len(y),
    )
    write_json(target / "changes.json", changes)
    print(f"Compared with Robust | corrected {changes['corrected']} | newly wrong {changes['newly_wrong']}")
    print(f"Target >=85% requires {int(np.ceil(0.85 * len(y)))}/{len(y)} correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--internal-only", action="store_true")
    args = parser.parse_args()
    try:
        torch.set_num_threads(2)
        with threadpool_limits(1, user_api="blas"):
            run(load_config("configs/pact.yaml"), args)
    except (PactError, ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"PACT: {exc}\n")
