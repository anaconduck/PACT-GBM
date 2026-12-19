"""Choose a common checkpoint and calibrate using inner validation predictions only."""

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from pact_gbm.exceptions import DataError

# Prespecified, post-warmup checkpoints. Prefer the earliest on ties.
CHECKPOINTS = (15, 20, 30, 40, 60, 80, 120, 160, 200)


def probabilities(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise DataError("Invalid probabilities for calibration")
    return p


def calibrate(values, calibration):
    p = probabilities(values)
    if calibration["status"] == "identity":
        return p
    slope, intercept = calibration["slope"], calibration["intercept"]
    if calibration["status"] != "fitted" or not np.isfinite([slope, intercept]).all() or slope <= 0:
        raise DataError("Invalid calibration coefficients")
    return expit(slope * logit(p.clip(1e-6, 1 - 1e-6)) + intercept)


def fit_sigmoid(y, p):
    x = logit(probabilities(p).clip(1e-6, 1 - 1e-6))[:, None]
    if np.unique(y).size < 2 or np.ptp(x) == 0:
        return dict(status="identity", slope=1.0, intercept=0.0)
    model = LogisticRegression(C=1.0, solver="lbfgs", random_state=0).fit(x, y)
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        return dict(status="identity", slope=1.0, intercept=0.0)
    return dict(status="fitted", slope=slope, intercept=float(model.intercept_[0]))


def inner_choice(runs, y):
    """Pool by patient, including uneven fold sizes. Score raw predictions before calibration."""
    y = np.asarray(y)
    if y.shape != (sum(len(r["val"]) for r in runs),) or not np.isin(y, [0, 1]).all():
        raise DataError("Invalid inner validation labels")
    candidates = []
    for epoch in CHECKPOINTS:
        parts = []
        for run in runs:
            trace = run.get("validation_trace", {})
            if len(trace.get(str(epoch), [])) != len(run["val"]):
                raise DataError("Incomplete validation checkpoint predictions")
            parts.append(probabilities(trace[str(epoch)]))
        p = np.concatenate(parts)
        loss = -np.log(np.where(y == 1, p, 1 - p).clip(1e-15, 1)).mean()
        candidates.append((float(loss), epoch, p))
    loss, epoch, p = min(candidates, key=lambda item: item[0])
    return p, dict(epochs=epoch, inner_loss=loss, calibration=fit_sigmoid(y, p))
