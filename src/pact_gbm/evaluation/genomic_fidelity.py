import numpy as np
from scipy.stats import spearmanr


def evaluation_residual_predictions(predictions: np.ndarray, labels: np.ndarray,
                                    class_means: np.ndarray, method: str) -> np.ndarray:
    """Offline conversion only; true labels never enter MRI classifier prediction."""
    if method in {"paired_absolute_pathway", "no_class_residual", "class_prototype"}:
        return predictions-class_means[labels]
    return predictions


def genomic_fidelity(predictions: np.ndarray, targets: np.ndarray, mask: np.ndarray,
                     weights: np.ndarray, names: list[str]) -> list[dict]:
    rows = []
    for m, name in enumerate(names):
        valid = mask[:, m] & np.isfinite(targets[:, m]) & np.isfinite(predictions[:, m])
        q, r = predictions[valid, m], targets[valid, m]
        zero = float(np.mean(r**2)) if len(r) else None
        mse = float(np.mean((q-r)**2)) if len(r) else None
        rho = float(spearmanr(q, r).statistic) if len(r) >= 3 and np.var(q) > 1e-12 and np.var(r) > 1e-12 else None
        rows.append({"pathway": name, "n": int(valid.sum()), "weight": float(weights[m]), "valid": bool(valid.any()),
                     "prediction_variance": float(np.var(q)) if len(q) else None, "mse": mse, "zero_baseline_mse": zero,
                     "mse_ratio": mse/zero if zero is not None and zero > 1e-12 else None, "spearman_rho": rho,
                     "undefined_reason": None if rho is not None else "insufficient_support_or_constant_predictions_or_targets"})
    return rows
