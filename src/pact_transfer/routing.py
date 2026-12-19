"""Privileged routing supervision on a shared two-expert MRI/RNA model."""

import numpy as np
import torch
from torch.nn import functional as F
from pact_gbm.exceptions import DataError, ResourceError
from pact_gbm.transfer.anchor_regressor import AnchorRegressor
from pact_gbm.transfer.partial_transport import solve_partial
from .targets import crossfit, residuals

ROUTES = (
    "route_paired",
    "route_uniform",
    "route_full",
    "route_reliable",
    "route_absolute",
    "route_shuffle",
    "route_no_balance",
    "pact_route",
)
PARAMS = dict(kl=0.25, balance=0.01, ramp=20)


def coupling(raw, y, ids, bank, seed, variant, mass, max_edges):
    keys, z, labels = bank
    paired = [k for k in ids if k in set(keys)]
    n = len(paired)
    rows = np.array([ids.index(k) for k in paired], dtype=int)
    if keys[:n] != paired or len(set(keys)) != len(keys) or not np.array_equal(y[rows], labels[:n]):
        raise DataError("Misaligned routing bank")
    if len(ids) * len(keys) > max_edges:
        raise ResourceError("Routing cost matrix exceeds configured budget")
    plan = np.zeros((len(ids), len(keys)))
    audit = dict(paired_rows=rows, blocks=[], cuts=[])
    if variant == "route_paired":
        plan[rows, np.arange(n)] = 1 / len(ids)
    elif variant == "route_uniform":
        allowed = (y[:, None] == labels[None, :]) & (np.asarray(ids)[:, None] != np.asarray(keys)[None, :])
        plan = allowed / allowed.sum(1, keepdims=True).clip(min=1) / len(ids)
    else:
        mask = np.isfinite(z)
        absolute = variant == "route_absolute"
        weights, details = crossfit(raw[rows], z, mask, labels, keys, seed, absolute)
        if variant == "route_full":
            weights = details["supported"].astype(float)
            weights /= max(weights.sum(), 1)
        audit.update(weights=weights, **details)
        # Match each query to bank values expressed in the same inner-fit coordinate system.
        cost = np.zeros_like(plan)
        allowed = np.zeros_like(plan, dtype=bool)

        def compare(ix, pred, available, train):
            _, (values, valid) = residuals(z, mask, labels, keys, train, np.arange(len(keys)), absolute)
            common = available[:, None, :] & valid[None, :, :]
            w = common * weights
            denom = w.sum(2)
            cost[ix] = (w * (pred[:, None, :] - values[None, :, :]) ** 2).sum(2) / denom.clip(min=1e-12)
            allowed[ix] = denom > 1e-12

        for cut in details["cuts"]:
            held = np.array([keys.index(k) for k in cut["held_out"]])
            train = np.array([keys.index(k) for k in cut["transform_fit"]])
            compare(rows[held], details["predicted"][held], details["available"][held], train)
        other = np.setdiff1d(np.arange(len(ids)), rows)
        if len(other):
            train = np.arange(len(keys))
            _, (r, m) = residuals(z, mask, labels, keys, train, np.arange(n), absolute)
            reg = AnchorRegressor(alpha=10).fit(raw[rows], r, m, paired)
            compare(other, *reg.predict(raw[other]), train)
        allowed[rows, np.arange(n)] = False
        allowed &= y[:, None] == labels[None, :]
        requested = 1.0 if variant in ("route_full", "route_reliable") else mass
        for c in (0, 1):
            ix = np.ix_(y == c, labels == c)
            block, diag = solve_partial(cost[ix], allowed[ix], requested, max_edges)
            audit["blocks"].append(dict(label=c, **diag))
            if diag["status"] == "optimal":
                plan[ix] = block.toarray() * (y == c).mean()
        audit.update(cost=cost, allowed=allowed)
    audit.update(plan=plan, active=bool(plan.sum() > 0), coverage=float((plan.sum(1) > 0).mean()))
    return torch.tensor(plan, dtype=torch.float64), audit


def routing_loss(student, teacher, plan, balance=True):
    mass = plan.sum(1)
    target = (plan @ teacher.detach().double()) / mass[:, None].clamp_min(1e-12)
    p = student.double().clamp_min(1e-12)
    per = F.kl_div(p.log(), target, reduction="none").sum(1)
    kl = (mass * per).sum() / mass.sum().clamp_min(1e-12)
    usage = p.mean(0)
    penalty = (usage * (usage * len(usage)).log()).sum() if balance else kl.new_zeros(())
    return kl, penalty
