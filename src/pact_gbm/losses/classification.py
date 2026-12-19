import numpy as np
import torch
import torch.nn.functional as functional

from pact_gbm.exceptions import DataError


def class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=2)
    if (counts == 0).any():
        raise DataError(f"Both fit MRI classes required, counts={counts.tolist()}")
    return len(labels)/(2*counts)


def classification_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor,
                        smoothing: float = 0.0) -> torch.Tensor:
    # Branch denominator is its valid sample count, independent of modality availability.
    return functional.cross_entropy(logits.float(), labels, weight=weights.float(), label_smoothing=smoothing,
                                    reduction="none").mean()
