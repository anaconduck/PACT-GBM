"""Cross-fitted reliability and cross-class partial transport for paired training examples."""

import numpy as np
from sklearn.model_selection import StratifiedKFold

from pact_gbm.data.pathway_scoring import FoldPathwayTransform
from pact_gbm.exceptions import DataError
from pact_gbm.paired_rank.transport import match
from pact_gbm.transfer.anchor_regressor import AnchorRegressor
from pact_gbm.transfer.residual_targets import ResidualTargetBuilder


def residuals(z, mask, labels, ids, train, probe, absolute=False):
    fit_ids = [ids[i] for i in train]
    transform = FoldPathwayTransform().fit(fit_ids, z[train], mask[train])
    scaled, valid = transform.transform(z, mask)
    if absolute:
        return tuple((scaled[ix], valid[ix]) for ix in (train, probe))
    target = ResidualTargetBuilder().fit(scaled[train], labels[train], fit_ids, valid[train])
    return tuple(target.transform(scaled[ix], labels[ix], valid[ix]) for ix in (train, probe))


def crossfit(x, z, mask, labels, ids, seed, absolute=False):
    """Paired rows first. Additional privileged-only rows supply training statistics."""
    n = len(x)
    y = labels[:n]
    if np.bincount(y, minlength=2).min() < 6:
        raise DataError("Need six measured pairs per class in each fit partition")
    pred, truth = np.zeros_like(z[:n]), np.zeros_like(z[:n])
    observed = np.zeros_like(mask[:n])
    availability = np.zeros_like(observed)
    cuts = []
    for fit, probe in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y):
        train = np.r_[fit, np.arange(n, len(z))]
        (r, m), (held, valid) = residuals(z, mask, labels, ids, train, probe, absolute)
        reg = AnchorRegressor(alpha=10).fit(x[fit], r[: len(fit)], m[: len(fit)], [ids[i] for i in fit])
        p, available = reg.predict(x[probe])
        availability[probe] = available
        pred[probe], truth[probe], observed[probe] = p, held, valid & available
        cuts.append(
            dict(transform_fit=[ids[i] for i in train], ridge_fit=reg.ids, held_out=[ids[i] for i in probe])
        )
    count = observed.sum(0)
    mean = np.where(observed, truth, 0).sum(0) / count.clip(min=1)
    ss = np.where(observed, (truth - mean) ** 2, 0).sum(0)
    error = np.where(observed, (truth - pred) ** 2, 0).sum(0)
    supported = (count >= 6) & (ss > 1e-10)
    r2 = np.where(supported, 1 - error / ss.clip(min=1e-10), 0)
    positive = r2.clip(min=0)
    weights = positive / positive.sum() if positive.sum() > 0 else np.zeros_like(r2)
    return weights, dict(
        cuts=cuts,
        available=availability,
        predicted=pred,
        observed=observed,
        truth=truth,
        r2=r2,
        supported=supported,
        count=count,
    )


def targets(raw, y, z, labels, ids, rows, seed, mass, max_edges, variant="pact"):
    mask = np.isfinite(z)
    absolute = variant in ("no_residual", "raw_full_uniform")
    weights, audit = crossfit(raw[rows], z, mask, labels, ids, seed, absolute)
    if variant in ("uniform", "raw_full_uniform", "residual_full_uniform"):
        weights = audit["supported"].astype(float)
        weights /= max(1, weights.sum())
    if variant in ("full_ot", "raw_full_uniform", "residual_full_uniform"):
        mass = 1.0
    if variant.startswith("mass_"):
        mass = int(variant.split("_")[1]) / 100
    n = len(rows)
    _, (r, m) = residuals(z, mask, labels, ids, np.arange(len(ids)), np.arange(n), absolute)
    plan, diagnostic, gain = match(r, m, y[rows], weights, mass, max_edges, record_cost=variant == "pact")
    pos, neg = [rows[y[rows] == c] for c in (1, 0)]
    if variant in ("independent", "random_coupling", "prototype", "random_targets"):
        from pact_gbm.transfer.partial_transport import solve_partial

        if variant == "independent" and plan.sum() > 0:
            plan = np.outer(plan.sum(1), plan.sum(0)) / plan.sum()
        elif variant == "prototype":
            plan = np.full((len(pos), len(neg)), mass / (len(pos) * len(neg)))
            diagnostic = dict(status="optimal", transported_mass=mass)
        elif variant == "random_coupling" and plan.sum() > 0:
            rng = np.random.default_rng(seed + 173)
            # Preserve transported mass and the multiset of row and column capacities.
            # Only swap patients with identical admissibility patterns.
            allowed = ((m[y[rows] == 1, None, :] & m[None, y[rows] == 0, :]) * weights).sum(2) > 1e-12
            for matrix, valid in ((plan, allowed), (plan.T, allowed.T)):
                _, groups = np.unique(valid, axis=0, return_inverse=True)
                for group in np.unique(groups):
                    ix = np.flatnonzero(groups == group)
                    matrix[ix] = matrix[rng.permutation(ix)]
        elif variant == "random_targets":
            rng = np.random.default_rng(seed + 173)
            from scipy.spatial.distance import cdist

            costs = cdist(
                rng.normal(size=(len(pos), z.shape[1])),
                rng.normal(size=(len(neg), z.shape[1])),
                "sqeuclidean",
            )
            random_plan, diagnostic = solve_partial(costs, np.ones_like(costs, bool), mass, max_edges)
            plan = random_plan.toarray()
        gain = np.zeros_like(gain)
        diagnostic = dict(status=diagnostic["status"], transported_mass=plan.sum(), control=variant)
    info = dict(
        **audit,
        bank=ids,
        paired_rows=rows,
        weights=weights,
        transport=diagnostic,
        matching_gain=gain,
        positive=pos,
        negative=neg,
        plan=plan,
    )
    if diagnostic["status"] != "optimal" or plan.sum() <= 0:
        return None, info
    return (pos, neg, plan / plan.sum()), info
