import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn import metrics

from pact_gbm.exceptions import DataError


def classification_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5, decisions=None
) -> dict:
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if (
        y.ndim != 1
        or p.shape != y.shape
        or not len(y)
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise DataError("Metrics require nonempty aligned binary labels and finite probabilities in [0,1]")
    if not set(y) <= {0, 1}:
        raise DataError("Metrics require labels 0/1")
    prediction = (p >= threshold).astype(int) if decisions is None else np.asarray(decisions)
    if prediction.shape != y.shape or not set(prediction) <= {0, 1}:
        raise DataError("Invalid aligned decisions")
    confusion = metrics.confusion_matrix(y, prediction, labels=[0, 1])
    tn, fp, fn, tp = confusion.ravel()
    two_classes = len(set(y)) == 2
    reason = (
        {}
        if two_classes
        else {
            k: "single_class_cohort"
            for k in [
                "auroc",
                "auprc",
                "mcc",
                "balanced_accuracy",
                "calibration_slope",
                "calibration_intercept",
            ]
        }
    )
    result = {
        "accuracy": float((tp + tn) / len(y)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "npv": float(tn / (tn + fn)) if tn + fn else None,
        "n": len(y),
        "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "prevalence": float(y.mean()),
        "threshold": threshold,
        "auroc": float(metrics.roc_auc_score(y, p)) if two_classes else None,
        "auprc": float(metrics.average_precision_score(y, p)) if two_classes else None,
        "balanced_accuracy": float(metrics.balanced_accuracy_score(y, prediction)) if two_classes else None,
        "macro_f1": float(metrics.f1_score(y, prediction, average="macro", labels=[0, 1], zero_division=0)),
        "mcc": float(metrics.matthews_corrcoef(y, prediction)) if two_classes else None,
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "brier": float(metrics.brier_score_loss(y, p)),
        "log_loss": float(metrics.log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "confusion_matrix": confusion.tolist(),
        "undefined_reasons": reason,
    }
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(
        np.mean(bins == b) * abs(y[bins == b].mean() - p[bins == b].mean())
        for b in range(10)
        if (bins == b).any()
    )
    result["ece_10_bins"] = float(ece)
    result["calibration_slope"] = result["calibration_intercept"] = None
    if two_classes and np.var(p) > 1e-12:
        logits = np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))
        fit = minimize(
            lambda x: np.mean(np.logaddexp(0, x[0] + x[1] * logits) - y * (x[0] + x[1] * logits)),
            [0.0, 1.0],
            method="BFGS",
        )
        fitted = expit(fit.x[0] + fit.x[1] * logits)
        design = np.column_stack([np.ones(len(y)), logits])
        hessian = design.T @ ((fitted * (1 - fitted))[:, None] * design)
        if (
            fit.success
            and np.isfinite(fit.x).all()
            and np.linalg.cond(hessian) < 1e8
            and max(abs(fit.x)) < 100
        ):
            result["calibration_intercept"], result["calibration_slope"] = map(float, fit.x)
        else:
            reason.update(
                {
                    "calibration_slope": "nonestimable_or_separation",
                    "calibration_intercept": "nonestimable_or_separation",
                }
            )
    elif two_classes:
        reason.update(
            {"calibration_slope": "constant_predictions", "calibration_intercept": "constant_predictions"}
        )
    for name in ["sensitivity", "specificity", "precision", "npv"]:
        if result[name] is None:
            reason[name] = "missing_denominator_class"
    return result
