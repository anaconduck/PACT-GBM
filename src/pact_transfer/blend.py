"""Nested, MRI-only probability stacking with PACT-Kernel as the reference."""

import numpy as np

from pact_gbm.exceptions import DataError
from .baselines import fit_baseline, predict
from .model import fit_partition

BLENDS = {"kernel_moe": "moe", "pact_hybrid": "pact_route"}


def brier_weight(y, kernel, expert):
    """Constrained least squares for one mixture coefficient, with kernel tie break."""
    delta = expert - kernel
    norm = delta @ delta
    return float(np.clip(delta @ (y - kernel) / norm, 0, 1)) if norm > 1e-12 else 0.0


def estimate(raw, y, ids, bank, seed, epochs, mass, max_edges):
    keys, z, labels = bank
    paired = np.isin(ids, keys)
    rng = np.random.default_rng(seed + 817)
    groups = np.empty(len(ids), dtype=int)
    for c in (0, 1):
        for p in (True, False):
            ix = rng.permutation(np.flatnonzero((y == c) & (paired == p)))
            groups[ix] = np.arange(len(ix)) % 3
    cuts = []
    oof = {name: np.zeros(len(ids)) for name in ("pact", *BLENDS.values())}
    for j in range(3):
        tr, va = np.flatnonzero(groups != j), np.flatnonzero(groups == j)
        if np.bincount(y[tr[paired[tr]]], minlength=2).min() < 6:
            return {name: dict(weight=0.0, status="insufficient_inner_pairs", cuts=[]) for name in BLENDS}
        train, held = ([ids[i] for i in ix] for ix in (tr, va))
        keep = ~np.isin(keys, held)
        retained = [k for k, ok in zip(keys, keep, strict=True) if ok]
        cuts.append(dict(fit=train, held=held, bank=retained))
        for name, scores in oof.items():
            fit = fit_partition if name == "pact" else fit_baseline
            state, _ = fit(
                raw[tr],
                y[tr],
                train,
                bank=(retained, z[keep], labels[keep]),
                variant=name,
                seed=seed,
                epochs=epochs,
                mass=mass,
                max_edges=max_edges,
            )
            scores[va] = predict(name, raw[va], state)
    if not np.isfinite(list(oof.values())).all():
        raise DataError("Nonfinite inner predictions")
    return {
        name: dict(
            weight=brier_weight(y, oof["pact"], oof[expert]),
            status="fitted",
            cuts=cuts,
            kernel_oof=oof["pact"],
            expert_oof=oof[expert],
        )
        for name, expert in BLENDS.items()
    }


def combine(paths, expert, weight):
    state = dict(weight=weight)
    for prefix, key in (("kernel_", "pact"), ("expert_", expert)):
        with np.load(paths[key], allow_pickle=False) as source:
            for k in source.files:
                if not k.startswith(("gene.", "fuse.router_g.", "rna_")):
                    state[prefix + k] = source[k]
    return state
