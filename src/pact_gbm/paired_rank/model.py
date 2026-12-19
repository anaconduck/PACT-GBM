"""Convex MRI classifier with transported ranking constraints. No RNA at inference."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from pact_gbm.data.splits import assert_disjoint
from pact_gbm.exceptions import DataError
from pact_gbm.paired_rank.features import design, patient
from pact_gbm.paired_rank.transport import build

MAIN = "pact_rank"
VARIANTS = (MAIN, "mri_only", "random_pairs", "same_marginals", "shuffle", "uniform", "absolute")
STRENGTHS = (0.25, 0.75, 1.5)
L2 = 0.25


def objective(theta, x, y, edges, strength):
    b, beta = theta[0], theta[1:]
    scores = x @ beta + b
    loss = (np.logaddexp(0, scores) - y * scores).sum() + L2 / 2 * (beta @ beta)
    gradient = expit(scores) - y
    if strength and edges is not None:
        pos, neg, q = edges
        margin = scores[pos, None] - scores[None, neg]
        factor = len(y) * strength * q
        loss += (factor * np.logaddexp(0, -margin)).sum()
        g = factor * expit(-margin)
        gradient[pos] -= g.sum(1)
        gradient[neg] += g.sum(0)
    return loss, np.r_[gradient.sum(), x.T @ gradient + L2 * beta]


def optimize(x, y, edges, strength, callback=None):
    if y.shape != (len(x),) or set(y) != {0, 1} or strength < 0:
        raise DataError("Invalid MRI labels or ranking penalty")
    result = minimize(
        objective,
        np.zeros(1 + x.shape[1]),
        args=(x, y, edges, strength),
        method="L-BFGS-B",
        callback=callback,
        jac=True,
        options={"maxiter": 200, "ftol": 1e-10},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise DataError(f"Ranking optimization failed: {result.message}")
    return result.x


def independent(p):
    return np.outer(p.sum(1), p.sum(0)) / p.sum() if p.sum() > 0 else p.copy()


def constraints(study, fit, probe, x, seed, variant, cache):
    if variant == "mri_only":
        return None, dict(variant=variant, mri_fit_ids=fit, rna_fit_ids=[], held_out=probe)
    source = "matched" if variant in (MAIN, "random_pairs", "same_marginals") else variant
    if source not in cache:
        cache[source] = build(study, fit, probe, x, seed, source)
    pos, neg, plan, meta = cache[source]
    if variant == "same_marginals":
        plan = independent(plan)
    elif variant == "random_pairs":
        rng = np.random.default_rng(seed)
        plan = plan[rng.permutation(len(pos))][:, rng.permutation(len(neg))]
    mass = plan.sum()
    audit = {**meta, "variant": variant, "plan": plan, "base_plan": source}
    if variant in {"random_pairs", "same_marginals"}:
        audit["base_transport"] = audit.pop("transport")
        audit.pop("matching_gain")
        audit["transport"] = {"status": "control", "transported_mass": mass}
    if mass <= 1e-12:
        return None, audit
    return (pos, neg, plan / mass), audit


def train_cut(study, fit, probe, features, seed, grid, *, trace=None):
    """Fit one split for all variants. This routine never requests probe labels."""
    assert_disjoint(fit, probe, study.plan["genes"])
    if not set(fit + probe) <= set(study.plan["ids"]):
        raise DataError("Unknown MRI patient")
    x, params = design(np.stack([features[i] for i in fit]))
    z, _ = design(np.stack([features[i] for i in probe]), params)
    y = study.y(fit)
    cache, models, audits, predictions = {}, {}, {}, {}
    for variant, strengths in grid.items():
        if variant not in VARIANTS:
            raise DataError("Unknown paired ranking method")
        edges, audit = constraints(study, fit, probe, x, seed, variant, cache)
        audits[variant] = audit
        models[variant] = []
        for c in strengths:
            # Store only scores from the inner split. Outcome lookup occurs after fitting.
            history = []

            def record(theta):
                history.append((x @ theta[1:] + theta[0], z @ theta[1:] + theta[0]))

            callback = record if trace is not None and variant == MAIN else None
            models[variant].append(optimize(x, y, edges, c, callback))
            if callback is not None:
                trace[c] = history
        predictions[variant] = [expit(z @ theta[1:] + theta[0]) for theta in models[variant]]
    return predictions, audits, models, params


def predict_mri(images, spatial, model):
    """One patient. Inputs are prepared slices and their verified Spatial feature cache."""
    x, _ = design(patient(images, spatial)[None, :], model)
    theta = model["theta"]
    if theta.shape != (x.shape[1] + 1,) or not np.isfinite(theta).all():
        raise DataError("Invalid MRI ranker")
    return float(expit(x[0] @ theta[1:] + theta[0]))
