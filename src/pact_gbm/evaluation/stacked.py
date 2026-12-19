"""Nonnegative logistic stacking on inner OOF scores. Shared across neural methods."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from pact_gbm.data.research_audit import csv
from pact_gbm.evaluation import hybrid
from pact_gbm.evaluation.manuscript import bootstrap
from pact_gbm.exceptions import DataError
from pact_gbm.training.operating_point import probabilities
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import read_json, write_json

COLUMNS = hybrid.COMPONENTS
RIDGE = 2.0


def protocol(study):
    return object_hash([hybrid.protocol(study), file_hash(Path(__file__))])


def fit_stack(scores, labels):
    """Fit a small, monotone logistic model. Constant inputs have zero effect."""
    x = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    if y.ndim != 1 or set(y) != {0, 1} or x.ndim != 2 or len(x) != len(y) or x.shape[1] not in (2, 3):
        raise DataError("Invalid stacking data")
    probabilities(x.ravel())
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    z = (x - center) / scale
    z[:, np.ptp(x, axis=0) == 0] = 0

    def objective(theta):
        b, beta = theta[0], theta[1:]
        eta = b + z @ beta
        residual = expit(eta) - y
        loss = np.sum(np.logaddexp(0, eta) - y * eta) + RIDGE / 2 * (beta @ beta)
        grad = np.r_[residual.sum(), z.T @ residual + RIDGE * beta]
        return loss, grad

    fit = minimize(
        objective,
        np.zeros(1 + x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] + [(0, None)] * x.shape[1],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise DataError(f"Stacking fit failed: {fit.message}")
    return dict(center=center, scale=scale, coef=fit.x[1:], intercept=float(fit.x[0]), ridge=RIDGE)


def predict_stack(scores, model):
    x = np.asarray(scores, dtype=float)
    beta = np.asarray(model["coef"], dtype=float)
    center = np.asarray(model["center"], dtype=float)
    scale = np.asarray(model["scale"], dtype=float)
    if (
        x.ndim != 2
        or beta.ndim != 1
        or x.shape[1] != len(beta)
        or len(beta) not in (2, 3)
        or center.shape != beta.shape
        or scale.shape != beta.shape
        or (scale <= 0).any()
        or (beta < 0).any()
        or not np.isfinite(np.r_[beta, center, scale, model["intercept"]]).all()
    ):
        raise DataError("Invalid stacking model or component count")
    probabilities(x.ravel())
    return probabilities(expit(model["intercept"] + ((x - center) / scale) @ beta))


def paired_report(data, method, resamples):
    """All rows share the same patients and class-stratified bootstrap draws."""
    grouped = data.groupby("patient_id")
    y = grouped.true_label.first().to_numpy()
    final = grouped.predicted_probability.mean().to_numpy()
    target = (final >= 0.5) == y
    auc = roc_auc_score(y, final)
    ref = bootstrap(y, final, resamples)
    rows = []
    for col in [*COLUMNS, "classical_only", "hybrid_v1", "predicted_probability"]:
        p = grouped[col].mean().to_numpy()
        decision = p >= 0.5
        correct = decision == y
        value = roc_auc_score(y, p)
        low, high = np.quantile(ref - bootstrap(y, p, resamples), [0.025, 0.975])
        rows.append(
            dict(
                model=method,
                component="stacked" if col == "predicted_probability" else col,
                patients=len(y),
                correct=int(correct.sum()),
                accuracy=correct.mean(),
                auroc=value,
                sensitivity=decision[y == 1].mean(),
                specificity=(~decision[y == 0]).mean(),
                brier=np.mean((p - y) ** 2),
                seed_disagreements=int(((data[col] >= 0.5).groupby(data.patient_id).nunique() > 1).sum()),
                stacked_minus_component_pp=100 * (target.mean() - correct.mean()),
                delta_auroc=auc - value,
                delta_auroc_low=low,
                delta_auroc_high=high,
                corrected=int((~correct & target).sum()),
                newly_wrong=int((correct & ~target).sum()),
            )
        )
    return rows


def verify_replay(data, path, source_protocol):
    """Compare only after prediction. Historical values are never used to fit the stack."""
    if not path.is_file():
        return {"status": "recomputed_only"}
    keys = ["patient_id", "seed", "fold"]
    old = pd.read_csv(path, float_precision="round_trip")
    required = {*keys, "hybrid_protocol", "true_label", "split_hash", "predicted_probability"}
    if (
        not required.issubset(old.columns)
        or old.duplicated(keys).any()
        or set(old.hybrid_protocol) != {source_protocol}
    ):
        raise DataError("Invalid historical Hybrid provenance")
    a = data.set_index(keys).sort_index()
    b = old.set_index(keys).sort_index()
    if (
        not a.index.equals(b.index)
        or not np.array_equal(a.true_label, b.true_label)
        or not np.array_equal(a.split_hash, b.split_hash)
        or not np.allclose(a.hybrid_v1, b.predicted_probability, rtol=0, atol=1e-12)
    ):
        raise DataError("Hybrid replay differs from saved OOF. Check Spatial inputs and environment.")
    return dict(status="verified", sha256=file_hash(path), predictions=len(a))


class Stacked:
    """Only fit on the MM-MoE inner OOF matrix and its two classical columns."""

    name = "Spatial + logistic stacking"
    threshold = "mean stacked probability >= 0.5"

    def __init__(self, study, out, *, previous_root=None):
        self.out = out
        self.protocol = protocol(study)
        self.resamples = study.cfg.experiments.bootstrap_resamples
        self.models = {}
        self.replay = {}
        self.source = hybrid.protocol(study)
        self.previous = previous_root / self.source[:16] if previous_root is not None else None
        self.rows, self.components, self.coefficients = [], [], []
        features = {i: hybrid.descriptor(study.extra_features[i]) for i in study.plan["ids"]}
        for fold in study.plan["folds"]:
            seed, number = fold["seed"], fold["fold"]
            # fit_fold checks inner coverage, trace hashes and exclusion of outer IDs.
            manifest, _ = hybrid.fit_fold(study, fold, features)
            ids = manifest["inner_ids"]
            if (
                sorted(ids) != sorted(fold["fit"])
                or set(ids) & set(fold["test"])
                or len(ids) != len(set(ids))
                or manifest["components"] != COLUMNS
            ):
                raise DataError("Stacking inner OOF identity mismatch")
            x = manifest["inner_predictions"]
            y = study.y(ids)
            model = fit_stack(x, y)
            control = fit_stack(x[:, 1:], y)
            self.models[seed, number] = model
            path = out.parent / "folds" / f"{seed}_{number}.json"
            legacy = manifest.pop("weights")
            write_json(
                path,
                dict(
                    protocol=self.protocol,
                    source_protocol=self.source,
                    stack=model,
                    classical_only=control,
                    hybrid_v1_weights=legacy,
                    **manifest,
                ),
            )
            digest = file_hash(path)
            for variant, params, cols in (
                ("stacked", model, COLUMNS),
                ("classical_only", control, COLUMNS[1:]),
            ):
                for j, col in enumerate(cols):
                    self.coefficients.append(
                        dict(
                            seed=seed,
                            fold=number,
                            variant=variant,
                            component=col,
                            center=params["center"][j],
                            scale=params["scale"][j],
                            coef=params["coef"][j],
                            intercept=params["intercept"],
                            ridge=RIDGE,
                            manifest_sha256=digest,
                        )
                    )
            side = manifest["test_side_predictions"]
            classical = predict_stack(side, control)
            for pid, (linear, trees), pc in zip(fold["test"], side, classical, strict=True):
                self.rows.append(
                    dict(
                        patient_id=pid,
                        seed=seed,
                        fold=number,
                        logistic=linear,
                        trees=trees,
                        classical_only=pc,
                        manifest_sha256=digest,
                        **dict(zip(["v1_" + c for c in COLUMNS], legacy)),
                    )
                )
        csv(out / "stack_coefficients.csv", self.coefficients)

    def combine(self, method, raw):
        keys = ["patient_id", "seed", "fold"]
        if raw.duplicated(keys).any():
            raise DataError("Duplicate stacking predictions")
        data = raw.rename(columns={"predicted_probability": "neural"}).merge(
            pd.DataFrame(self.rows), on=keys, how="outer", validate="one_to_one", indicator=True
        )
        if not (data.pop("_merge") == "both").all() or not (data.threshold == 0.5).all():
            raise DataError("Unmatched stacking OOF or invalid threshold")
        # Replay V1 on exactly the same inputs for a paired comparison only.
        data["hybrid_v1"] = (data[COLUMNS].to_numpy() * data[["v1_" + c for c in COLUMNS]].to_numpy()).sum(1)
        data["predicted_probability"] = np.nan
        for key, g in data.groupby(["seed", "fold"]):
            data.loc[g.index, "predicted_probability"] = predict_stack(g[COLUMNS], self.models[key])
        probabilities(data.predicted_probability)
        data["predicted_label"] = (data.predicted_probability >= 0.5).astype(int)
        data["stack_protocol"] = self.protocol
        if self.previous is not None and (self.previous / "summary.json").is_file():
            meta = read_json(self.previous / "summary.json")
            if meta["hybrid_protocol"] != self.source:
                raise DataError("Hybrid source protocol mismatch")
            self.replay[method] = verify_replay(data, self.previous / "oof" / f"{method}.csv", self.source)
        else:
            self.replay[method] = dict(status="recomputed_only")
        self.components.extend(paired_report(data, method, self.resamples))
        return data

    def finish(self):
        csv(self.out / "stack_components.csv", self.components)
        active = sum(int(m["coef"][0] > 0) for m in self.models.values())
        return dict(
            stack_protocol=self.protocol,
            hybrid_v1_replay=self.replay,
            shared_weight_reference=hybrid.REFERENCE,
            neural_active_folds=active,
            total_folds=len(self.models),
            predictor="PACT-GBM + logistic stacking" if active else "MRI stacking (zero neural coefficient)",
            threshold=self.threshold,
            components=[r for r in self.components if r["model"] == "pact_gbm"],
        )
