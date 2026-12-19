"""Internal MRI ensemble. No neural fitting or selection on outer predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from pact_gbm.data.research_audit import csv
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.evaluation.manuscript import bootstrap
from pact_gbm.exceptions import DataError
from pact_gbm.models.spatial import BASE_WIDTH, LOCAL_WIDTH, MIN_SUPPORT
from pact_gbm.training.design import directory
from pact_gbm.training.operating_point import calibrate, inner_choice, probabilities
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import read_json, write_json

DEEP = BASE_WIDTH - 32
REFERENCE = "adapted_mm_moe"
COMPONENTS = ["neural", "logistic", "trees"]


def protocol(study):
    return object_hash([study.fingerprint, sklearn.__version__, file_hash(Path(__file__))])


def descriptor(features):
    """Per-subject summaries. Never concatenate slices across a support gap."""
    x = np.asarray(features, dtype=np.float64)
    if x.shape != (16, BASE_WIDTH + LOCAL_WIDTH + 1) or not np.isfinite(x).all():
        raise DataError("Expected finite spatial MRI [16,1025]")
    support = x[:, -1]
    valid = support >= MIN_SUPPORT
    if not valid.any() or ((support < 0) | (support > 1)).any():
        raise DataError("Invalid spatial coverage")
    local = x[:, DEEP:-1]
    kept = local[valid]
    # Peak sustained across three sampled positions. Short sequences use
    # the longest available window. Invalid positions always break windows.
    for width in (3, 2, 1):
        starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid, width).all(1))
        if starts.size:
            peak = local[starts[:, None] + np.arange(width)].mean(1).max(0)
            break
    return np.concatenate([x[valid, :DEEP].mean(0), kept.mean(0), kept.std(0), peak])


def fit_predict(features, fit, probe, labels):
    """Both classical models see the same training patients. No probe labels."""
    assert_disjoint(fit, probe)
    y = np.asarray(labels(fit))
    if not probe or y.shape != (len(fit),) or set(y) != {0, 1}:
        raise DataError("Expected two classes in MRI fit and a nonempty probe")
    train, test = (np.stack([features[i] for i in group]) for group in (fit, probe))
    scaler = StandardScaler().fit(train)
    # Balance deep and handcrafted blocks irrespective of dimension.
    scale = np.sqrt(np.repeat([DEEP, train.shape[1] - DEEP], [DEEP, train.shape[1] - DEEP]))

    def transform(x):
        return scaler.transform(x).clip(-5, 5) / scale

    linear = LogisticRegression(C=4.0, class_weight="balanced", max_iter=1000, random_state=17)
    linear.fit(transform(train), y)
    trees = ExtraTreesClassifier(
        n_estimators=256,
        max_depth=5,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced",
        random_state=17,
        n_jobs=1,
    )
    trees.fit(train[:, DEEP:], y)
    return np.column_stack(
        [linear.predict_proba(transform(test))[:, 1], trees.predict_proba(test[:, DEEP:])[:, 1]]
    )


def select_weights(y, predictions):
    """Select one common mixture using only MM-MoE inner OOF predictions."""
    y = np.asarray(y)
    x = np.asarray(predictions, dtype=float)
    if y.ndim != 1 or set(y) != {0, 1} or x.shape != (len(y), 3):
        raise DataError("Invalid ensemble validation data")
    probabilities(x.ravel())
    baseline = roc_auc_score(y, x[:, 0])
    trials = []
    for units in range(5):
        for linear in range(units + 1):
            w = np.array([8 - units, linear, units - linear]) / 8
            p = x @ w
            auc = roc_auc_score(y, p)
            # Smooth the decision boundary to reduce sensitivity to one patient.
            margin = (2 * y - 1) * (p - 0.5)
            soft = expit(margin / 0.05).mean()
            brier = np.mean((p - y) ** 2)
            score = soft + auc - brier - 0.02 * (1 - w[0]) ** 2
            trials.append(
                dict(
                    weights=w,
                    auroc=auc,
                    brier=brier,
                    soft_accuracy=soft,
                    accuracy=np.mean((p >= 0.5) == y),
                    score=score,
                    eligible=auc >= baseline - 0.005,
                )
            )
    best = max((t for t in trials if t["eligible"]), key=lambda t: t["score"])
    for t in trials:
        t["selected"] = t is best
    return best["weights"], trials


def fit_fold(study, f, features):
    """Compute classical OOF in the exact order of the selected validation traces."""
    fit, test = f["fit"], f["test"]
    assert_disjoint(fit, test)
    if sorted(fit + test) != sorted(study.plan["ids"]):
        raise DataError("Incomplete outer split")
    ids = [i for cut in f["inner"] for i in cut["test"]]
    if sorted(ids) != sorted(fit):
        raise DataError("Invalid hybrid inner OOF coverage")
    for cut in f["inner"]:
        assert_disjoint(cut["fit"], cut["test"], test)
        if sorted(cut["fit"] + cut["test"]) != sorted(fit):
            raise DataError("Hybrid training split mismatch")
    base = directory(study) / f"{f['seed']}_{f['fold']}" / REFERENCE
    best = read_json(base / "selection.json")["best"]
    runs, validation = [], []
    for job, cut in zip(best["jobs"], f["inner"], strict=True):
        run = read_json(Path(job) / "complete.json")
        if (
            Path(job).parent.parent != base
            or run["fit"] != cut["fit"]
            or run["val"] != cut["test"]
            or run["method"] != REFERENCE
            or run["seed"] != f["seed"]
            or object_hash(run["validation_trace"]) != run["trace_hash"]
        ):
            raise DataError("Unverified hybrid validation trace")
        runs.append(run)
        validation.append(fit_predict(features, cut["fit"], cut["test"], study.y))
    y = study.y(ids)
    p, choice = inner_choice(runs, y)
    if choice["calibration"] != best["calibration"] or choice["epochs"] != best["epochs"]:
        raise DataError("Hybrid checkpoint differs from validated reference")
    matrix = np.column_stack([calibrate(p, choice["calibration"]), np.vstack(validation)])
    weights, trials = select_weights(y, matrix)
    side = fit_predict(features, fit, test, study.y)
    manifest = dict(
        split=f,
        inner_ids=ids,
        inner_predictions=matrix,
        inner_trace_hashes=[r["trace_hash"] for r in runs],
        components=COMPONENTS,
        weights=weights,
        test_side_predictions=side,
        reference=REFERENCE,
    )
    return manifest, trials


class Hybrid:
    """Fit once per split, then apply identical side predictions and weights to every method."""

    def __init__(self, study, out):
        self.out = out
        self.protocol = protocol(study)
        self.resamples = study.cfg.experiments.bootstrap_resamples
        features = {i: descriptor(study.extra_features[i]) for i in study.plan["ids"]}
        self.rows = []
        self.components = []
        decisions = []
        for f in study.plan["folds"]:
            manifest, trials = fit_fold(study, f, features)
            seed, fold = f["seed"], f["fold"]
            path = out.parent / "folds" / f"{seed}_{fold}.json"
            write_json(path, dict(protocol=self.protocol, sklearn=sklearn.__version__, **manifest))
            digest = file_hash(path)
            for t in trials:
                weights = dict(zip(COMPONENTS, t["weights"]))
                decisions.append(
                    dict(
                        seed=seed,
                        fold=fold,
                        reference=REFERENCE,
                        **weights,
                        **{k: v for k, v in t.items() if k != "weights"},
                        manifest_sha256=digest,
                    )
                )
            for pid, (linear, trees) in zip(f["test"], manifest["test_side_predictions"], strict=True):
                self.rows.append(
                    dict(
                        patient_id=pid,
                        seed=seed,
                        fold=fold,
                        logistic=linear,
                        trees=trees,
                        **dict(zip(["w_" + k for k in COMPONENTS], manifest["weights"])),
                        manifest_sha256=digest,
                    )
                )
        csv(out / "hybrid_selection.csv", decisions)
        self.selected = [r for r in decisions if r["selected"]]

    def combine(self, method, raw):
        data = raw.rename(columns={"predicted_probability": "neural"}).merge(
            pd.DataFrame(self.rows),
            on=["patient_id", "seed", "fold"],
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not (data.pop("_merge") == "both").all() or not (data.threshold == 0.5).all():
            raise DataError("Unmatched hybrid OOF or invalid threshold")
        p = data[COMPONENTS].to_numpy()
        w = data[["w_" + k for k in COMPONENTS]].to_numpy()
        probabilities(p.ravel())
        data["predicted_probability"] = probabilities((w * p).sum(1))
        data["predicted_label"] = (data.predicted_probability >= 0.5).astype(int)
        data["hybrid_protocol"] = self.protocol
        # Descriptive comparisons only, after mixtures are frozen for every split.
        grouped = data.groupby("patient_id")
        y = grouped.true_label.first()
        neural = grouped.neural.mean()
        neural_ok = (neural >= 0.5) == y
        # bootstrap() uses a fixed seed and the same stratified indices for
        # every vector aligned to y. Never resample the repeated seeds as patients.
        reference = bootstrap(y.to_numpy(), neural.to_numpy(), self.resamples)
        original_auc = roc_auc_score(y, neural)
        for k in [*COMPONENTS, "predicted_probability"]:
            values = grouped[k].mean()
            ok = (values >= 0.5) == y
            auc = roc_auc_score(y, values)
            samples = bootstrap(y.to_numpy(), values.to_numpy(), self.resamples)
            low, high = np.quantile(samples - reference, [0.025, 0.975])
            votes = (data[k] >= 0.5).groupby(data.patient_id).nunique()
            self.components.append(
                dict(
                    model=method,
                    component="hybrid" if k == "predicted_probability" else k,
                    patients=len(y),
                    correct=int(ok.sum()),
                    accuracy=ok.mean(),
                    auroc=auc,
                    delta_auroc=auc - original_auc,
                    delta_auroc_low=low,
                    delta_auroc_high=high,
                    delta_accuracy_pp=100 * (ok.mean() - neural_ok.mean()),
                    seed_disagreements=int((votes > 1).sum()),
                    corrected=int((~neural_ok & ok).sum()),
                    newly_wrong=int((neural_ok & ~ok).sum()),
                )
            )
        return data

    def finish(self):
        csv(self.out / "hybrid_components.csv", self.components)
        return dict(
            hybrid_protocol=self.protocol,
            shared_weight_reference=REFERENCE,
            blended_folds=sum(int(r["neural"] < 1) for r in self.selected),
            total_folds=len(self.selected),
            components=[r for r in self.components if r["model"] == "pact_gbm"],
        )
