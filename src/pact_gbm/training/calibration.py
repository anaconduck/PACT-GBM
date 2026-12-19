import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict:
    if len(np.unique(labels)) < 2 or len(labels) < 4 or not np.isfinite(logits).all():
        return {"temperature": 1.0, "status": "unavailable", "reason": "insufficient_validation_support"}

    def objective(log_temperature):
        scaled = logits/np.exp(log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1)-scaled[np.arange(len(labels)), labels]))

    fit = minimize_scalar(objective, bounds=(-4, 4), method="bounded")
    return {"temperature": float(np.exp(fit.x)) if fit.success else 1.,
            "status": "fitted" if fit.success else "unavailable", "source": "internal_validation_only"}


def calibrated_probabilities(logits: np.ndarray, calibration: dict) -> np.ndarray:
    return softmax(logits/calibration["temperature"], axis=1)
