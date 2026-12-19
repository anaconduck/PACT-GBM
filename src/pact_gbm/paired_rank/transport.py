"""Class-conditional residual matching for paired discriminative training."""

import numpy as np
from sklearn.model_selection import StratifiedKFold

from pact_gbm.data.pathway_scoring import FoldPathwayTransform
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.exceptions import DataError, ResourceError
from pact_gbm.transfer.partial_transport import solve_partial
from pact_gbm.transfer.residual_targets import ResidualTargetBuilder
from pact_gbm.utils.hashing import object_hash


def signature(x, r, valid, y):
    # Unit-length signatures are directions of within-class MRI/RNA covariance.
    out = []
    for c in (0, 1):
        group = y == c
        z = x[group] - x[group].mean(0)
        mask = valid[group]
        values = np.where(mask, r[group], 0)
        centered = np.where(mask, values - values.sum(0) / mask.sum(0).clip(min=1), 0)
        cross = z.T @ centered
        cross[:, mask.sum(0) < 3] = 0
        out.append(cross / np.linalg.norm(cross, axis=0).clip(min=1e-10))
    return np.stack(out)


def agreement(x, r, mask, y, seed):
    """Only credit a pathway for agreement across different classes AND disjoint patients."""
    if min(np.bincount(y, minlength=2)) < 6:
        raise DataError("Need six paired anchors per class for disjoint halves")
    pairs = []
    partitions = []
    for repeat in range(8):
        a, b = next(StratifiedKFold(2, shuffle=True, random_state=seed + repeat).split(x, y))
        left = signature(x[a], r[a], mask[a], y[a])
        right = signature(x[b], r[b], mask[b], y[b])
        pairs.append((left * right[::-1]).sum(axis=1).mean(0))
        partitions.append([a, b])
    scores = np.asarray(pairs)
    # Split dispersion is a shrinkage term, not a standard error or a p-value.
    utility = np.maximum(scores.mean(0) - 0.5 * scores.std(0), 0)
    total = utility.sum()
    return (utility / total if total > 1e-9 else np.zeros_like(utility)), scores, partitions


def match(r, mask, labels, weights, mass, max_edges, *, record_cost=False):
    pos, neg = (np.flatnonzero(labels == c) for c in (1, 0))
    if len(pos) * len(neg) > max_edges:
        raise ResourceError("Paired transport exceeds configured edge limit")
    shared = mask[pos, None, :] & mask[None, neg, :]
    w = shared * weights
    denom = w.sum(2)
    r = np.where(mask, r, 0.0)
    diff = (r[pos, None, :] - r[None, neg, :]) ** 2
    costs = (w * diff).sum(2) / denom.clip(min=1e-12)
    plan, diagnostics = solve_partial(costs, denom > 1e-12, mass, max_edges)
    if record_cost:
        diagnostics.update(cost=costs, allowed=denom > 1e-12)
    p = plan.toarray()
    if diagnostics["status"] != "optimal":
        return p, diagnostics, np.zeros(len(weights))
    # Difference from an independent coupling with exactly the same marginals.
    independent = np.outer(p.sum(1), p.sum(0)) / mass
    gain = (((independent - p)[:, :, None] * w * diff) / denom.clip(min=1e-12)[:, :, None]).sum((0, 1)) / mass
    return p, diagnostics, gain


def build(study, fit, probe, x, seed, variant):
    """The only RNA reader for this model. No validation or test outcomes are requested."""
    genes = study.plan["genes"]
    assert_disjoint(fit, probe, genes)
    if not set(fit + probe) <= set(study.plan["ids"]) or len(x) != len(fit):
        raise DataError("Invalid MRI membership")
    if variant not in ("matched", "shuffle", "uniform", "absolute"):
        raise DataError("Unknown transport ablation")
    ids = [i for i in fit if i in study.rna]
    bank = ids + genes
    if any(study.records[i]["is_external"] for i in bank + fit):
        raise DataError("External patient in training partition")
    raw, mask = study.raw(bank)
    labels = study.y(bank)
    n = len(ids)
    y = labels[:n]
    rows = np.array([fit.index(i) for i in ids], dtype=int)
    if not n or min(np.bincount(y, minlength=2)) < 6:
        raise DataError("Insufficient anchor support for paired ranking")
    permutation = np.arange(len(bank))
    if variant == "shuffle":
        rng = np.random.default_rng(seed)
        for c in (0, 1):
            ix = rng.permutation(np.flatnonzero(y == c))
            permutation[ix] = np.roll(ix, 1)
    raw, mask = raw[permutation], mask[permutation]
    transform = FoldPathwayTransform().fit(bank, raw, mask)
    scores, valid = transform.transform(raw, mask)
    residual = ResidualTargetBuilder().fit(scores, labels, bank, valid)
    r, m = residual.transform(scores, labels, valid)
    if variant == "absolute":
        r, m = scores, valid
    r, m = r[:n], m[:n]
    weights, rep, partitions = agreement(x[rows], r, m, y, seed)
    if variant == "uniform":
        valid_both = (m[y == 0].sum(0) >= 3) & (m[y == 1].sum(0) >= 3)
        weights = valid_both / max(1, valid_both.sum())
    cfg = study.cfg.experiments
    plan, diagnostics, gain = match(r, m, y, weights, cfg.transport_mass, cfg.max_edges)
    pos, neg = rows[y == 1], rows[y == 0]
    audit = dict(
        variant=variant,
        anchor_ids=ids,
        rna_fit_ids=bank,
        mri_fit_ids=fit,
        held_out=probe,
        expression_hash=object_hash([np.where(mask, raw, 0), mask]),
        transform=transform.metadata(),
        residual=residual.metadata(),
        permutation=permutation,
        partitions=partitions,
        signatures=rep,
        weights=weights,
        matching_gain=gain,
        transport=diagnostics,
        positive_indices=pos,
        negative_indices=neg,
        plan=plan,
    )
    return pos, neg, plan, audit
