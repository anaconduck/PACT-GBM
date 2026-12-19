"""Local contrasts and consistency across adjacent MRI slices."""

import numpy as np
from scipy.ndimage import uniform_filter
from .model import predict_primary
from pact_gbm.exceptions import DataError
from pact_gbm.models.spatial import MIN_SUPPORT
from pact_gbm.paired_rank.features import patient


def neighborhood(image):
    """Five fields over a 9x9 center and the remaining pixels in a 25x25 square."""
    mask = (image != 0).all(axis=0)
    both = mask & mask[::-1]
    if both.mean() < MIN_SUPPORT:
        return None
    t1, gd, t2, flair = np.clip(image.astype(float), -6, 6)
    fields = np.stack([t1, gd, t2, flair, gd - t1])
    masked = np.concatenate([both[None], fields * both, fields**2 * both])

    def sums(width):
        return uniform_filter(masked, size=(1, width, width), mode="constant") * width**2

    core = sums(9)
    shell = sums(25) - core
    valid = (core[0] >= 0.9 * 81) & (shell[0] >= 0.8 * (625 - 81))
    valid &= valid[::-1].copy()
    if not valid.any():
        return None
    c, c2 = np.split(core[1:] / core[0].clip(min=1), 2)
    r, r2 = np.split(shell[1:] / shell[0].clip(min=1), 2)
    rel = c - c[:, ::-1]
    contrast = c - r
    # Relative intensity patterns only. No lesion labels or segmentation input.
    scores = np.stack(
        [
            np.maximum(rel[4], 0) * np.maximum(c[1], 0),
            np.maximum((rel[2] + rel[3]) / 2, 0) * np.maximum(c[3], 0),
            np.maximum(-contrast[4], 0) * np.maximum(r[4], 0) * np.maximum(c[2], 0),
        ]
    )
    values = np.concatenate(
        [c, r, contrast, rel, np.sqrt(np.maximum(c2 - c**2, 0)), np.sqrt(np.maximum(r2 - r**2, 0))]
    )
    return valid, np.where(valid, scores, 0), values


def context(images):
    """Pool high responses and persistence only across immediately adjacent sampled planes."""
    images = np.asarray(images)
    if images.shape != (16, 4, 224, 224) or not np.isfinite(images).all():
        raise DataError("Expected finite RAS MRI [16,4,224,224]")
    # Streaming window avoids retaining all full-resolution feature maps.
    previous = None
    rows = []
    for image in images:
        item = neighborhood(image)
        if item is None:
            previous = None
            continue
        valid, scores, fields = item
        shared = np.zeros_like(scores)
        if previous is not None:
            shared = np.minimum(previous, scores)
        previous = scores
        row = []
        for score, persistent in zip(scores, shared, strict=True):
            # Preserve ties and ignore zero responses when the map is sparse.
            k = max(1, int(np.ceil(0.01 * valid.sum())))
            cutoff = np.partition(score[valid], -k)[-k]
            selected = valid & (score > 1e-8) & (score >= cutoff - 1e-10)
            if not selected.any():
                row.append(np.zeros(fields.shape[0] + 3))
                continue
            row.append(
                np.r_[
                    fields[:, selected].mean(1),
                    score[selected].mean(),
                    persistent[selected].mean(),
                    np.minimum(score, 1)[valid].mean(),
                ]
            )
        rows.append(np.stack(row))
    if not rows:
        raise DataError("No adequately supported MRI neighborhood")
    a = np.stack(rows)
    # Keep cross-channel measurements together when pooling the strongest planes.
    by_score = np.argsort(a[:, :, -3], axis=0, kind="stable")[-3:]
    peaks = a[by_score, np.arange(a.shape[1])].mean(0)
    return np.stack([a.mean(0), a.std(0), peaks]).ravel()


def predict_mri(images, spatial, state):
    values = np.r_[patient(images, spatial), context(images)]
    return float(predict_primary(values[None], state)[0])
