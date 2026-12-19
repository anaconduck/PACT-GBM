"""Fit-only RBF logistic regression with optional transported pairwise ranking."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedKFold
from pact_gbm.exceptions import DataError
from pact_gbm.paired_rank.model import objective


def kernel(x, basis, gamma):
    return np.exp(-gamma * cdist(x, basis, "sqeuclidean"))


def design(raw):
    center = raw.mean(0)
    scale = raw.std(0).clip(min=1e-6)
    basis = np.clip((raw - center) / scale, -4, 4)
    gamma = 1.0 / max(1e-12, basis.shape[1] * basis.var())
    # Use the exact positive eigenspace so the Euclidean penalty is the RKHS norm.
    values, vectors = np.linalg.eigh(kernel(basis, basis, gamma))
    ok = values > 1e-10
    root = np.sqrt(values[ok])
    return (
        vectors[:, ok] * root,
        vectors[:, ok] / root,
        dict(center=center, scale=scale, basis=basis, gamma=gamma),
    )


def rank_terms(scores, edges):
    """Ordinary PACT pairs or positive RNA margins from the reference comparator."""
    pos, neg, q = edges[:3]
    gaps = scores[None, neg] - scores[pos, None]
    if len(edges) == 4:
        gaps = gaps + edges[3]
    return (q * np.logaddexp(0, gaps)).sum(), q * expit(gaps)


def weighted_objective(theta, x, y, edges, strength, weights):
    reference = edges is not None and len(edges) == 4
    value, gradient = objective(theta, x, y, None if reference else edges, strength)
    logits = theta[0] + x @ theta[1:]
    if reference:
        rank, g = rank_terms(logits, edges)
        factor = len(y) * strength
        delta_rank = np.zeros_like(logits)
        delta_rank[edges[0]] -= g.sum(axis=1)
        delta_rank[edges[1]] += g.sum(axis=0)
        value += factor * rank
        gradient[1:] += factor * (x.T @ delta_rank)
    adjust = weights - 1
    delta = adjust * (expit(logits) - y)
    value += adjust @ (np.logaddexp(0, logits) - logits * y)
    return value, gradient + np.r_[delta.sum(), x.T @ delta]


def solve(raw, y, edges, strength, epochs, weights, history=None):
    x, dual_map, state = design(raw)

    def loss(theta):
        return weighted_objective(theta, x, y, edges, strength, weights)

    def record(theta):
        scores = theta[0] + x @ theta[1:]
        cls = weights @ (np.logaddexp(0, scores) - scores * y) / len(y)
        rank = 0.0
        if edges is not None:
            rank, _ = rank_terms(scores, edges)
        history.append([len(history) + 1, cls, rank, None, loss(theta)[0] / len(y)])

    result = minimize(
        loss,
        np.zeros(1 + x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        callback=record if history is not None else None,
        options={"maxiter": epochs, "ftol": 1e-11, "gtol": 1e-7},
    )
    if (not result.success and result.status != 1) or not np.isfinite(result.fun):
        raise DataError(f"Kernel optimization failed: {result.message}")
    if history is not None and not history:
        record(result.x)
    state.update(dual=dual_map @ result.x[1:], bias=result.x[0])
    return state, bool(result.success)


def fit(raw, y, ids, edges, seed, strength, epochs, audit, *, adaptive=True):
    weights = np.ones(len(y))
    cuts = []
    if adaptive and np.bincount(y).min() >= 3:
        pilot = np.zeros(len(y))
        for tr, va in StratifiedKFold(3, shuffle=True, random_state=seed).split(raw, y):
            s, _ = solve(raw[tr], y[tr], None, 0, epochs, np.ones(len(tr)))
            held = np.clip((raw[va] - s["center"]) / s["scale"], -4, 4)
            pilot[va] = expit(kernel(held, s["basis"], s["gamma"]) @ s["dual"] + s["bias"])
            cuts.append(dict(fit=[ids[i] for i in tr], held=[ids[i] for i in va]))
        weights += np.minimum(np.abs(y - pilot), 0.75)
        for c in (0, 1):
            weights[y == c] /= weights[y == c].mean()
        audit["pilot"] = pilot
    history = []
    state, converged = solve(raw, y, edges, strength, epochs, weights, history)
    audit.update(
        active=edges is not None,
        history=history,
        pilot_cuts=cuts,
        sample_weight=weights,
        converged=converged,
        solver="rbf_lbfgs",
    )
    return state, audit
