import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from pact_gbm.exceptions import DataError


def paired_bootstrap(labels: np.ndarray, predictions: dict[str, np.ndarray], reference: str,
                     resamples: int = 2000, seed: int = 17) -> dict:
    y = np.asarray(labels)
    if len(set(y)) != 2:
        return {"status": "undefined", "reason": "single_class_cohort"}
    if any(len(p) != len(y) for p in predictions.values()) or reference not in predictions:
        raise DataError("Bootstrap predictions must be patient-aligned and include reference")
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in predictions}
    precision_samples = {k: [] for k in predictions}
    for _ in range(resamples):
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=int((y == c).sum()), replace=True) for c in [0, 1]])
        for name, p in predictions.items():
            samples[name].append(roc_auc_score(y[idx], np.asarray(p)[idx]))
            precision_samples[name].append(average_precision_score(y[idx], np.asarray(p)[idx]))
    return {"resamples": resamples, "unit": "patient", "uncertainty": "patient sampling conditional on trained models",
            "auroc": {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in samples.items()},
            "auprc": {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in precision_samples.items()},
            "paired_difference": {k: np.quantile(np.asarray(samples[reference])-v, [0.025, 0.975]).tolist()
                                  for k, v in samples.items() if k != reference}}


def permutation_test(labels: np.ndarray, first: np.ndarray, second: np.ndarray,
                     permutations: int = 5000, seed: int = 17) -> dict:
    y, first, second = np.asarray(labels), np.asarray(first), np.asarray(second)
    if len(set(y)) != 2:
        return {"p_value": None, "reason": "single_class_cohort"}
    if first.shape != y.shape or second.shape != y.shape:
        raise DataError("Permutation test requires aligned patients")
    delta = float(roc_auc_score(y, first)-roc_auc_score(y, second))
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(permutations):
        swap = rng.random(len(y)) < 0.5
        a, b = np.where(swap, second, first), np.where(swap, first, second)
        permuted = roc_auc_score(y, a)-roc_auc_score(y, b)
        exceed += abs(permuted) >= abs(delta)-1e-12
    return {"delta_auroc": delta, "p_value": (exceed+1)/(permutations+1), "permutations": permutations,
            "null": "Within each patient, the two methods' predictions are exchangeable conditional on labels and fitted models",
            "alternative": "two_sided"}


def holm(p_values: list[float | None], family_size: int | None = None) -> list[float | None]:
    m = family_size if family_size is not None else len(p_values)
    if m < len(p_values):
        raise DataError("Prespecified family size cannot be smaller than supplied tests")
    available = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    out = [None]*len(p_values)
    previous = 0.
    for rank, (p, i) in enumerate(available):
        if not 0 <= p <= 1:
            raise DataError("p-values must be in [0,1]")
        previous = max(previous, min(1., (m-rank)*p))
        out[i] = previous
    return out


def paired_dz(deltas: np.ndarray) -> dict:
    values = np.asarray(deltas, dtype=float)
    if len(values) < 2 or np.std(values, ddof=1) <= 1e-12:
        return {"value": None, "reason": "fewer_than_two_seeds_or_zero_variance"}
    return {"value": float(values.mean()/values.std(ddof=1)), "interpretation": "descriptive_seed_effect_only"}
