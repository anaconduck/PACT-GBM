"""Fit-local class balancing and per-epoch loss normalization for partial pairing."""

import numpy as np

from pact_gbm.exceptions import DataError


def branch_plan(ids, labels, rna_ids, rna_y):
    """Fit patients only. A paired MRI is counted once in each applicable branch."""
    y, g = np.asarray(labels), np.asarray(rna_y)
    if (
        len(set(ids)) != len(ids)
        or len(set(rna_ids)) != len(rna_ids)
        or y.shape != (len(ids),)
        or g.shape != (len(rna_ids),)
        or not np.isin(y, [0, 1]).all()
        or not np.isin(g, [0, 1]).all()
    ):
        raise DataError("Invalid fit IDs or labels in branch balancing")
    lookup = dict(zip(rna_ids, g))
    paired = []
    for pid, label in zip(ids, y):
        if pid in lookup:
            if label != lookup[pid]:
                raise DataError("Conflicting labels for a measured fit pair")
            paired.append(label)

    plan = {}
    for branch, values, coefficient in (("mri", y, 1.0), ("gene", g, 0.5), ("joint", paired, 0.5)):
        counts = np.bincount(np.asarray(values, dtype=int), minlength=2)
        if not counts.all():
            raise DataError(f"Balanced {branch} requires both classes in its fit partition")
        plan[branch] = dict(
            counts=counts.tolist(), weights=(len(values) / (2 * counts)).tolist(), coefficient=coefficient
        )
    return plan


def batch_factor(branch, size, mri_steps):
    """Multiply weighted batch mean by its sample share, in units of MRI optimizer steps."""
    return branch["coefficient"] * size * mri_steps / sum(branch["counts"])
