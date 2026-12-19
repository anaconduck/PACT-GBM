from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from pact_gbm.data.pathway_scoring import FoldPathwayTransform
from pact_gbm.exceptions import UnavailableError
from pact_gbm.transfer.anchor_regressor import AnchorRegressor
from pact_gbm.transfer.residual_targets import ResidualTargetBuilder


@dataclass
class ReliabilityResult:
    weights: np.ndarray
    predictions: np.ndarray
    targets: np.ndarray
    valid: np.ndarray
    metadata: dict


class CrossfitReliability:
    def __init__(self, folds: int = 3, alpha: float = 10, seed: int = 17):
        self.folds, self.alpha, self.seed = folds, alpha, seed

    def fit(
        self,
        frozen_anchor_features: np.ndarray,
        anchor_ids: list[str],
        anchor_labels: np.ndarray,
        scores: np.ndarray,
        masks: np.ndarray,
        rna_ids: list[str],
        rna_labels: np.ndarray,
        absolute: bool = False,
    ) -> ReliabilityResult:
        counts = np.bincount(anchor_labels, minlength=2)
        if min(counts) < self.folds:
            raise UnavailableError(
                f"Cross-fitting requires >= {self.folds} anchors/class; found {counts.tolist()}"
            )
        predictions = np.zeros((len(anchor_ids), scores.shape[1]))
        targets = np.zeros_like(predictions)
        valid = np.zeros_like(predictions, dtype=bool)
        index = {pid: i for i, pid in enumerate(rna_ids)}
        folds = []
        splitter = StratifiedKFold(self.folds, shuffle=True, random_state=self.seed)
        for fold, (train, test) in enumerate(splitter.split(frozen_anchor_features, anchor_labels)):
            excluded = {anchor_ids[i] for i in test}
            allowed = np.asarray([pid not in excluded for pid in rna_ids])
            transform = FoldPathwayTransform().fit(
                [pid for pid in rna_ids if pid not in excluded], scores[allowed], masks[allowed]
            )
            standardized, standardized_mask = transform.transform(scores, masks)
            residual = ResidualTargetBuilder().fit(
                standardized[allowed],
                rna_labels[allowed],
                [pid for pid in rna_ids if pid not in excluded],
                standardized_mask[allowed],
            )
            if absolute:
                r, rm = standardized, standardized_mask
            else:
                r, rm = residual.transform(standardized, rna_labels, standardized_mask)
            train_rna = [index[anchor_ids[i]] for i in train]
            test_rna = [index[anchor_ids[i]] for i in test]
            regressor = AnchorRegressor(self.alpha).fit(
                frozen_anchor_features[train], r[train_rna], rm[train_rna], [anchor_ids[i] for i in train]
            )
            pred, pmask = regressor.predict(frozen_anchor_features[test])
            predictions[test] = pred
            targets[test] = r[test_rna]
            valid[test] = pmask & rm[test_rna]
            folds.append(
                {
                    "fold": fold,
                    "train_anchor_ids": regressor.ids,
                    "heldout_ids": sorted(excluded),
                    "transform_fit_ids": transform.ids,
                    "pathway_fit_ids": regressor.fit_ids_by_pathway,
                }
            )
        error = np.where(valid, (predictions - targets) ** 2, 0).sum(0)
        denominator = np.where(valid, targets**2, 0).sum(0)
        raw = np.where(
            (denominator > 1e-10) & (valid.sum(0) >= self.folds),
            np.maximum(0, 1 - error / np.maximum(denominator, 1e-10)),
            0,
        )
        weights = raw / raw.sum() if raw.sum() > 1e-10 else np.zeros_like(raw)
        return ReliabilityResult(
            weights,
            predictions,
            targets,
            valid,
            {
                "inner_folds": folds,
                "raw_utility": raw,
                "error": error,
                "zero_baseline_error": denominator,
                "counts": valid.sum(0),
                "reason": None if weights.any() else "no_verified_predictable_pathway",
            },
        )
