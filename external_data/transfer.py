"""Cross-fitted privileged teacher gains for PACT. Only outer-fit records enter here."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from pact_gbm.exceptions import DataError
from pact_transfer.baselines import rna_input

PRIMARY = "pact_gain"
VARIANTS = {
    PRIMARY: "pact",
    "gain_no_kd": "pact",
    "gain_no_rank": "pact",
    "gain_no_gate": "pact",
    "gain_budget": "pact",
    "gain_uniform": "pact",
    "gain_shuffle": "shuffle",
    "gain_no_residual": "no_residual",
    "gain_no_reliability": "uniform",
    "gain_full_ot": "full_ot",
    "gain_independent": "independent",
}
PARAMS = dict(inner=3, teacher_l2=1.0, kd=1.0, max_rank=4.0, gain="positive_relative_brier")


def train_teacher(train, probe, y):
    """L2 logistic teacher. The final column is the intercept."""

    def loss(beta):
        f = train @ beta[:-1] + beta[-1]
        d = expit(f) - y
        value = (
            np.logaddexp(0, (1 - 2 * y.astype(float)) * f).sum()
            + PARAMS["teacher_l2"] * (beta[:-1] @ beta[:-1]) / 2
        )
        return value, np.r_[train.T @ d + PARAMS["teacher_l2"] * beta[:-1], d.sum()]

    result = minimize(
        loss, np.zeros(train.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200}
    )
    if not result.success or not np.isfinite(result.x).all():
        raise DataError("Teacher optimization failed")
    return expit(probe @ result.x[:-1] + result.x[-1])


def scaled(a, b):
    mean = a.mean(0)
    sd = a.std(0).clip(min=1e-6)
    return [np.clip((v - mean) / sd, -4, 4) / np.sqrt(a.shape[1]) for v in (a, b)]


def teach(x, y, rows, values, ids, seed):
    """Fit paired teachers with identical rows and MRI design, adding one RNA block."""
    labels = y[rows]
    if np.bincount(labels, minlength=2).min() < PARAMS["inner"]:
        raise DataError("Insufficient paired classes for teacher cross-fitting")
    base = np.zeros(len(rows))
    joint = np.zeros(len(rows))
    cuts = []
    for tr, va in StratifiedKFold(PARAMS["inner"], shuffle=True, random_state=seed).split(rows, labels):
        fit, probe = rows[tr], rows[va]
        blocks = [scaled(x[fit, a:b], x[probe, a:b]) for a, b in ((0, 1997), (1997, 2093))]
        f, h = [np.column_stack(group) for group in zip(*blocks, strict=True)]
        rna, stats = rna_input(values[tr])
        held, _ = rna_input(values[va], stats)
        # Remove constant columns, including a universally present validity bit.
        variable = np.ptp(rna, axis=0) > 1e-10
        rna, held = rna[:, variable], held[:, variable]
        # Keep both the pathway values and validity indicators on a fixed scale.
        rna, held = [np.clip(v, -4, 4) / np.sqrt(values.shape[1]) for v in (rna, held)]
        base[va] = train_teacher(f, h, labels[tr])
        joint[va] = train_teacher(np.c_[f, rna], np.c_[h, held], labels[tr]) if variable.any() else base[va]
        cuts.append(dict(fit=[ids[i] for i in fit], held=[ids[i] for i in probe]))
    return base, joint, cuts


def gains(y, base, joint):
    before = (y - base) ** 2
    after = (y - joint) ** 2
    return np.clip((before - after) / np.maximum(before, 1e-8), 0, 1)


def prepare(meta, y, rows, teacher, variant):
    """Preserve the original transport normalization, so low gain also reduces total influence."""
    base, joint, cuts = teacher
    gain = gains(y[rows], base, joint)
    if variant == "gain_no_gate":
        gain = np.ones_like(gain)
    gate = np.zeros(len(y))
    gate[rows] = gain
    plan = np.asarray(meta["plan"])
    retained = 0.0
    if variant == "gain_uniform":
        plan = np.full_like(plan, 1.0 / plan.size, dtype=float)
    if (meta["active"] or variant == "gain_uniform") and variant != "gain_no_rank":
        factor = np.sqrt(gate[meta["positive"], None] * gate[None, meta["negative"]])
        retained = float((plan * factor).sum() / plan.sum())
        if variant != "gain_budget":
            plan = plan * factor
    if variant == "gain_budget":
        # Match distillation even if no OT block was active.
        gain = np.full_like(gain, gain.mean())
    kd = np.zeros(len(y))
    soft = np.zeros(len(y))
    if variant != "gain_no_kd":
        kd[rows] = PARAMS["kd"] * gain
        soft[rows] = joint
    terms = dict(
        meta,
        active=retained > 0,
        plan=plan,
        strength=PARAMS["max_rank"] * retained,
        kd_weight=kd,
        kd_target=soft,
    )
    return terms, dict(
        teacher_cuts=cuts,
        teacher_rows=rows,
        mri_oof=base,
        joint_oof=joint,
        gate=gain,
        mean_gate=float(gain.mean()),
        retained=retained,
        rank_strength=terms["strength"],
        kd_mass=float(kd.sum()),
        transfer_active=bool(retained > 0 or kd.sum() > 0),
    )


def objective(theta, design, labels, edges, strength, weights, kd, target):
    from pact_transfer.kernel import weighted_objective

    loss, gradient = weighted_objective(theta, design, labels, edges, strength, weights)
    logits = theta[0] + design @ theta[1:]
    d = kd * (expit(logits) - target)
    return loss + kd @ (np.logaddexp(0, logits) - target * logits), gradient + np.r_[d.sum(), design.T @ d]
