"""Ranking-only PACT with an MRI-only kernel export and neural comparator utilities."""

import numpy as np
from torch import nn

from pact_gbm.exceptions import DataError
from .targets import targets

VARIANTS = ("pact", "primary_only", "shuffle")
ABLATIONS = ("no_residual", "uniform", "independent", "full_ot")
CONTROLS = ("random_coupling", "random_targets", "prototype")
FRACTIONS = ("paired_25", "paired_50", "paired_75")
MASSES = ("mass_25", "mass_50", "mass_90")
EXTENDED = (*VARIANTS, *ABLATIONS, *CONTROLS, *FRACTIONS, *MASSES)
ABLATION_STRENGTHS = {"ot_1": 1.0, "flat_1": 1.0, "ot_025": 0.25, "flat_025": 0.25}
FEATURE_STAGES = {"deep_only": 896, "add_spatial": 1280, "add_focal": 1700}
EXPLORATORY = (
    "raw_full_uniform",
    "residual_full_uniform",
    *FEATURE_STAGES,
    "no_pilot",
    "no_pilot_mri",
    *ABLATION_STRENGTHS,
)
MRI_CONTROLS = ("primary_only", "no_pilot_mri", *FEATURE_STAGES)
EPOCHS = 200
STRENGTH = 4.0


class Projection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, 32), nn.Tanh())
        self.classifier = nn.Linear(32, 1)

    def forward(self, x):
        h = self.project(x)
        return self.classifier(h).flatten(), h


def predict_primary(raw, state):
    """No labels, identities, RNA or reference bank at inference."""
    x = np.asarray(raw, dtype=float)
    if "input_width" in state:
        if x.ndim != 2 or x.shape[1] != int(state["input_width"]):
            raise DataError("Expected full MRI feature vector for stage replay")
        x = x[:, : len(state["center"])]
    if x.ndim != 2 or x.shape[1:] != state["center"].shape or not np.isfinite(x).all():
        raise DataError("Expected aligned finite primary descriptors")
    z = np.clip((x - state["center"]) / state["scale"], -4, 4)
    from scipy.special import expit

    if "basis" in state:
        from .kernel import kernel

        return expit(kernel(z, state["basis"], state["gamma"]) @ state["dual"] + state["bias"])
    h = np.tanh(z @ state["projection"].T + state["offset"])

    return expit(h @ state["head"] + state["bias"])


def exposed(y, seed, fraction):
    rng = np.random.default_rng(seed + 71)
    keep = []
    for c in (0, 1):
        group = rng.permutation(np.flatnonzero(y == c))
        keep.extend(group[: int(np.ceil(len(group) * fraction))])
    return np.array(sorted(keep), dtype=int)


def fit_partition(
    raw,
    y,
    ids,
    *,
    bank=None,
    seed=17,
    variant="pact",
    mass=0.75,
    max_edges=1_000_000,
    epochs=EPOCHS,
    shuffle_seed=None,
):
    """Fit on the supplied training partition only. Bank is (ids, scores, labels)."""
    raw, y = np.asarray(raw, dtype=float), np.asarray(y)
    if (
        raw.ndim != 2
        or not min(raw.shape)
        or not np.isfinite(raw).all()
        or len(ids) != len(raw)
        or len(set(ids)) != len(ids)
        or y.shape != (len(ids),)
        or set(y) != {0, 1}
        or variant not in (*EXTENDED, *EXPLORATORY)
        or epochs < 1
    ):
        raise DataError("Invalid binary training partition")
    y = y.astype(int)
    edges = None
    audit = dict(fit=ids, variant=variant, seed=seed)
    if variant not in MRI_CONTROLS:
        if bank is None:
            raise DataError("Paired privileged data required")
        keys, z, labels = bank
        z, labels = np.asarray(z, dtype=float), np.asarray(labels)
        lookup = {pid: j for j, pid in enumerate(keys)}
        if (
            len(lookup) != len(keys)
            or z.ndim != 2
            or not z.shape[1]
            or len(z) != len(keys)
            or np.isinf(z).any()
            or labels.shape != (len(keys),)
            or not set(labels) <= {0, 1}
        ):
            raise DataError("Invalid privileged feature bank")
        rows = np.array([i for i, k in enumerate(ids) if k in lookup], dtype=int)
        order = [lookup[ids[i]] for i in rows] + [j for j, k in enumerate(keys) if k not in set(ids)]
        z, labels = z[order], labels[order].astype(int)
        if not np.array_equal(y[rows], labels[: len(rows)]):
            raise DataError("Inconsistent paired labels")
        if variant in FRACTIONS:
            fraction = int(variant.split("_")[1]) / 100
            keep = exposed(y[rows], seed, fraction)
            ix = np.r_[keep, np.arange(len(rows), len(z))]
            rows = rows[keep]
            order = [order[i] for i in ix]
            z, labels = z[ix], labels[ix]
        if variant == "shuffle":
            rng = np.random.default_rng(seed if shuffle_seed is None else shuffle_seed)
            perm = np.arange(len(z))
            for c in (0, 1):
                group = rng.permutation(np.flatnonzero(y[rows] == c))
                perm[group] = np.roll(group, 1)
            z = z[perm]
            audit["permutation"] = perm
        if variant in FRACTIONS and np.bincount(y[rows], minlength=2).min() < 6:
            from pact_gbm.exceptions import UnavailableError

            raise UnavailableError("Fewer than six exposed pairs in one class")
        if variant in ("prototype", "flat_1", "flat_025"):
            # Same paired membership and labels, independent of RNA values.
            pos, neg = (rows[y[rows] == c] for c in (1, 0))
            if not len(pos) or not len(neg) or len(pos) * len(neg) > max_edges:
                raise DataError("Invalid uniform ranking block")
            q = np.full((len(pos), len(neg)), 1 / (len(pos) * len(neg)))
            edges = (pos, neg, q)
            meta = dict(
                positive=pos,
                negative=neg,
                plan=q * mass,
                bank=[],
                paired_rows=rows,
                transport=dict(status="uniform_control", transported_mass=mass),
            )
        else:
            edges, meta = targets(
                raw, y, z, labels, [keys[i] for i in order], rows, seed, mass, max_edges, variant
            )
        audit.update(meta)
    from .kernel import fit

    strength = ABLATION_STRENGTHS.get(variant, STRENGTH)
    audit["strength"] = strength
    if variant in FEATURE_STAGES:
        if raw.shape[1] != 1997:
            raise DataError("Feature stages require the 1997-column MRI schema")
        raw = raw[:, : FEATURE_STAGES[variant]]
        audit["feature_width"] = raw.shape[1]
    state, audit = fit(
        raw,
        y,
        ids,
        edges,
        seed,
        strength,
        epochs,
        audit,
        adaptive=variant not in ("no_pilot", "no_pilot_mri", *FEATURE_STAGES),
    )
    if variant in FEATURE_STAGES:
        state["input_width"] = 1997
    return state, audit


class PACTClassifier:
    """Binary classifier on independent aligned rows, with NaN for missing privileged values."""

    def __init__(self, random_state=17, transport_mass=0.75):
        self.random_state = random_state
        self.transport_mass = transport_mass

    def fit(self, X, y, privileged=None):
        self.state_ = None
        ids = [str(i) for i in range(len(X))]
        bank = None
        if privileged is not None:
            z = np.asarray(privileged, dtype=float)
            if z.ndim != 2 or len(z) != len(ids) or np.isinf(z).any() or not z.shape[1]:
                raise DataError("Expected aligned privileged matrix")
            use = np.isfinite(z).any(1)
            if use.any():
                bank = ([i for i, ok in zip(ids, use, strict=True) if ok], z[use], np.asarray(y)[use])
        self.state_, details = fit_partition(
            X,
            y,
            ids,
            bank=bank,
            seed=self.random_state,
            mass=self.transport_mass,
            variant="pact" if bank else "primary_only",
        )
        self.transfer_active_ = details["active"]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        if getattr(self, "state_", None) is None:
            raise DataError("Fit before inference")
        p = predict_primary(X, self.state_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
