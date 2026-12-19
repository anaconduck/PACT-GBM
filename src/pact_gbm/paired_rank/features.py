"""Patient-local MRI features. No identifiers, labels, segmentation or RNA."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from pact_gbm.evaluation.hybrid import descriptor
from pact_gbm.exceptions import DataError
from pact_gbm.models.spatial import MIN_SUPPORT
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import read_json


def focal(images):
    """Summarize co-located contrast, texture and bilateral anomaly across RAS slices."""
    images = np.asarray(images, dtype=np.float32)
    if images.shape != (16, 4, 224, 224) or not np.isfinite(images).all():
        raise DataError("Expected finite four-channel RAS slices")
    rows = []
    for image in images:
        mask = (image != 0).all(0)
        if mask.mean() < MIN_SUPPORT:
            continue
        both = mask & mask[::-1]
        footprint = uniform_filter(both.astype(np.float32), size=9, mode="constant")
        valid = footprint >= 0.90
        if not valid.any():
            continue
        x = np.clip(image, -6, 6)
        denom = gaussian_filter(both.astype(np.float32), 1.5).clip(min=1e-5)
        smoothed = gaussian_filter(x * both, (0, 1.5, 1.5)) / denom
        t1, gd, t2, flair = smoothed
        change = gd - t1
        # Contralateral differences are relative signals, not physical enhancement.
        excess = np.maximum(change - change[::-1], 0)
        fluid = np.maximum((t2 + flair - t2[::-1] - flair[::-1]) / 2, 0)
        joint = excess * np.maximum(gd, 0) * np.maximum(flair, 0)
        focus = np.maximum(change, 0) * np.maximum(gd, 0)
        signals = np.stack(
            [
                change,
                excess,
                fluid,
                joint,
                focus,
                fluid * excess,
                np.maximum(flair, 0) * np.maximum(-t1, 0),
                np.maximum(t2 - flair, 0) * fluid,
            ]
        )
        local = uniform_filter(signals * both, size=(1, 9, 9), mode="constant") / footprint.clip(min=0.01)
        broad = uniform_filter(signals * both, size=(1, 25, 25), mode="constant")
        mass = uniform_filter(both.astype(np.float32), size=25, mode="constant")
        broad /= mass.clip(min=0.01)
        # Pool fields at shared high-response locations, not independent peak coordinates.
        fields = np.concatenate([smoothed, signals, local, broad, local - broad])[:, valid]
        scores = local[[2, 3, 4]][:, valid]
        loc = []
        for a in scores:
            k = max(1, int(np.ceil(0.01 * a.size)))
            cutoff = np.partition(a, -k)[-k]
            # Preserve reflection invariance when there are tied maxima.
            loc.extend(fields[:, a >= cutoff].mean(1))
        row = np.r_[
            loc,
            np.quantile(local[:, valid], [0.95, 0.995], axis=1).ravel(),
            (local[:, valid] > 1).mean(1),
            (local[:, valid] > 2).mean(1),
        ]
        rows.append(row)
    if not rows:
        raise DataError("No adequate bilateral brain support for paired ranking")
    a = np.stack(rows)
    return np.r_[a.mean(0), a.std(0), np.quantile(a, 0.90, axis=0)]


def patient(images, spatial):
    return np.r_[descriptor(spatial), focal(images)]


def read_patient(study, pid):
    record = study.records[pid]
    path = Path(record["prepared_path"])
    meta = read_json(path.with_suffix(".json"))
    if (
        record["is_external"]
        or record["qc_status"] != "passed"
        or meta["sequence_order"] != ["t1", "t1ce", "t2", "flair"]
        or meta["segmentation_used_for_input"] is not False
        or file_hash(path) != meta["tensor_hash"]
    ):
        raise DataError("Cannot verify internal prepared MRI")
    with np.load(path, allow_pickle=False) as z:
        return patient(z["images"], study.extra_features[pid])


def design(x, params=None):
    """Equalize block norms and add smooth empirical threshold features for local signals."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or x.shape[1] <= 1280 or not np.isfinite(x).all():
        raise DataError("Invalid patient descriptors")
    if params is None:
        params = {"center": x.mean(0), "scale": np.maximum(x.std(0), 1e-6)}
    z = np.clip((x - params["center"]) / params["scale"], -4, 4)
    deep = z[:, :896]
    blocks = [deep / np.sqrt(896)]
    for block in [z[:, 896:1280], z[:, 1280:]]:
        # A block of stumps approximates thresholds without learning high-variance splits.
        thresholds = np.concatenate([np.tanh(3 * (block - t)) for t in (-0.75, 0, 0.75)], axis=1)
        blocks.extend([block / np.sqrt(2 * block.shape[1]), thresholds / np.sqrt(2 * thresholds.shape[1])])
    return np.column_stack(blocks), params
