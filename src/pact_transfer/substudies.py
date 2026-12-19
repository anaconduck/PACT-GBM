"""Additional refits on outer training sets. No held-out RNA or labels are accepted."""

import numpy as np
from .baselines import fit_baseline, predict, BASELINES
from .model import fit_partition, exposed

MAIN = ("primary_only", "ef", "lf", "moe", "paired_kd", "mkd", "rank_transfer", "pact")
SENSITIVITY = ("moe", "paired_kd", "mkd", "pact")
PERCENT = (0, 10, 25, 50, 75, 100)
SHUFFLES = 19


def refit(x, y, ids, test, bank, seed, epochs, cfg):
    keys, z, labels = bank
    paired = np.array([i for i, k in enumerate(ids) if k in set(keys)], dtype=int)
    n = len(paired)
    if [ids[i] for i in paired] != keys[:n] or not np.array_equal(labels[:n], y[paired]):
        raise ValueError("Expected aligned training pairs before RNA-only donors")
    scores, missing, access = {}, {}, {}

    def train(name, method, ix, take, **kwargs):
        sub = [ids[i] for i in ix]
        b = ([keys[i] for i in take], z[take], labels[take])
        params = dict(seed=seed, epochs=epochs, variant=method, bank=None if method == "primary_only" else b)
        if method in BASELINES:
            state, _ = fit_baseline(x[ix], y[ix], sub, **params)
        else:
            state, _ = fit_partition(
                x[ix], y[ix], sub, **params, max_edges=cfg.max_edges, mass=cfg.transport_mass, **kwargs
            )
        scores[name] = predict(method, test, state)

    access["paired_only"] = keys[:n]
    for method in MAIN:
        train("only_" + method, method, paired, np.arange(n))
    all_rows = np.arange(len(y))
    for pct in PERCENT[:-1]:
        keep = exposed(labels[:n], seed, pct / 100)
        take = np.r_[keep, np.arange(n, len(keys))]
        access[str(pct)] = [keys[i] for i in take]
        support = np.bincount(labels[keep], minlength=2).min()
        for method in SENSITIVITY:
            name = f"{method}_{pct}"
            if method == "pact" and pct == 0:
                continue  # Matched primary-only score.
            if method in ("paired_kd", "mkd") and not pct:
                missing[name] = "No paired teacher at 0%"
            elif method == "paired_kd" and support < 3:
                missing[name] = "OOF teacher needs >=3 pairs per class"
            elif method == "pact" and support < 6:
                missing[name] = "Reliability requires >=6 pairs per class"
            elif method != "pact" or pct == 10:
                train(name, method, all_rows, take)
            # PACT 25/50/75 are already refitted in the main ablation loop.
    for j in range(1, SHUFFLES):
        train(f"shuffle_{j}", "shuffle", all_rows, np.arange(len(keys)), shuffle_seed=seed + 10007 * j)
    return dict(scores=scores, missing=missing, access=access)
