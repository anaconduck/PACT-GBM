from dataclasses import dataclass

import numpy as np

from pact_gbm.config import Config
from pact_gbm.models.spatial import patient_descriptors
from pact_gbm.data.pathway_scoring import FoldPathwayTransform
from pact_gbm.exceptions import UnavailableError
from pact_gbm.transfer.anchor_regressor import AnchorRegressor
from pact_gbm.transfer.crossfit_reliability import CrossfitReliability
from pact_gbm.transfer.partial_transport import PartialTransport
from pact_gbm.transfer.residual_targets import ResidualTargetBuilder
from pact_gbm.utils.hashing import array_hash, implementation_hash, object_hash


@dataclass
class TargetBank:
    targets: np.ndarray
    mask: np.ndarray
    confidence: np.ndarray
    paired: np.ndarray
    weights: np.ndarray
    scores: np.ndarray
    score_mask: np.ndarray
    transform: FoldPathwayTransform
    residual: ResidualTargetBuilder
    metadata: dict


def build_targets(
    config: Config,
    method: str,
    seed: int,
    mri_ids: list[str],
    mri_y: np.ndarray,
    features: np.ndarray,
    rna_ids: list[str],
    rna_y: np.ndarray,
    raw: np.ndarray,
    raw_mask: np.ndarray,
) -> TargetBank:
    rng = np.random.default_rng(seed)
    # Prefix sampling happens before any transform or donor construction.
    selection = np.random.default_rng(config.experiments.selection_seed)
    common = set(rna_ids) & set(mri_ids)
    visible = set()
    for label in (0, 1):
        group = sorted(pid for pid, y in zip(mri_ids, mri_y) if pid in common and y == label)
        visible.update(selection.permutation(group)[: int(len(group) * config.experiments.anchor_fraction)])
    keep = np.array([p not in common or p in visible for p in rna_ids], dtype=bool)
    rna_ids = [p for p, k in zip(rna_ids, keep) if k]
    raw, raw_mask, rna_y = raw[keep], raw_mask[keep], rna_y[keep]
    rna_index = {pid: i for i, pid in enumerate(rna_ids)}
    exposed = np.array([i for i, p in enumerate(mri_ids) if p in visible], dtype=int)
    transform = FoldPathwayTransform().fit(rna_ids, raw, raw_mask)
    clean_scores, clean_mask = transform.transform(raw, raw_mask)
    permutation = np.arange(len(rna_ids))
    if (
        method == "within_class_gene_shuffle"
        and min(np.bincount(mri_y[exposed], minlength=2)) >= config.experiments.inner_folds
    ):
        from sklearn.model_selection import StratifiedKFold

        # Derange within each cross-fit holdout so that no original held-out RNA can enter its fit.
        shuffle = np.random.default_rng(config.experiments.shuffle_seed)
        splitter = StratifiedKFold(config.experiments.inner_folds, shuffle=True, random_state=seed)
        for _, test in splitter.split(exposed, mri_y[exposed]):
            for label in (0, 1):
                rows = shuffle.permutation(
                    [rna_index[mri_ids[i]] for i in exposed[test] if mri_y[i] == label]
                ).astype(int)
                permutation[rows] = np.roll(rows, 1)
        raw, raw_mask = raw[permutation], raw_mask[permutation]
    scores, score_mask = transform.transform(raw, raw_mask)
    residual = ResidualTargetBuilder().fit(scores, rna_y, rna_ids, score_mask)
    absolute = method in {"no_class_residual", "paired_absolute_pathway"}
    bank, bank_mask = (scores, score_mask) if absolute else residual.transform(scores, rna_y, score_mask)
    targets = np.zeros((len(mri_ids), 50))
    mask = np.zeros_like(targets, dtype=bool)
    confidence = np.zeros(len(mri_ids))
    paired = np.zeros(len(mri_ids), dtype=bool)
    paired[exposed] = True
    weights = np.zeros(50)
    metadata = {
        "mri_fit_ids": mri_ids,
        "rna_fit_ids": rna_ids,
        "anchor_ids": [mri_ids[i] for i in exposed],
        "anchor_fraction": config.experiments.anchor_fraction,
        "anchor_counts": np.bincount(mri_y[exposed], minlength=2),
        "shuffle_permutation": permutation,
        "moved": int((permutation != np.arange(len(permutation))).sum()),
        "transform": transform.metadata(),
        "residual": residual.metadata(),
        "transport": {},
    }
    descriptor = patient_descriptors(config, features)
    active_method = method not in {
        "mri_only",
        "gene_only",
        "adapted_mm_moe",
        "adapted_mm_ef",
        "adapted_mm_lf",
        "late_logits",
        "dense_attention",
        "label_smoothing",
        "generic_paired_kd",
    }
    if active_method and len(exposed):
        anchor_rows = [rna_index[mri_ids[i]] for i in exposed]
        try:
            reliability = CrossfitReliability(
                config.experiments.inner_folds, config.experiments.ridge_alpha, seed
            ).fit(
                descriptor[exposed],
                [mri_ids[i] for i in exposed],
                mri_y[exposed],
                raw,
                raw_mask,
                rna_ids,
                rna_y,
                absolute,
            )
            weights = reliability.weights
            metadata["reliability"] = {
                **reliability.metadata,
                "predictions": reliability.predictions,
                "targets": reliability.targets,
                "valid": reliability.valid,
            }
        except UnavailableError as error:
            metadata["unavailable_reason"] = str(error)
        if (
            method in {"no_reliability", "class_prototype", "random_targets"}
            and "unavailable_reason" not in metadata
        ):
            active = bank_mask.any(0)
            weights = active / max(active.sum(), 1)
        if weights.any():
            targets[exposed], mask[exposed] = bank[anchor_rows], bank_mask[anchor_rows]
            confidence[exposed] = 1
            unpaired = np.flatnonzero(~paired)
            if method not in {
                "paired_absolute_pathway",
                "paired_residual_only",
                "no_unpaired_transfer",
                "class_prototype",
                "random_targets",
            } and len(unpaired):
                regressor = AnchorRegressor(config.experiments.ridge_alpha).fit(
                    descriptor[exposed],
                    bank[anchor_rows],
                    bank_mask[anchor_rows],
                    [mri_ids[i] for i in exposed],
                )
                prediction, prediction_mask = regressor.predict(descriptor)
                for y in [0, 1]:
                    src = unpaired[mri_y[unpaired] == y]
                    dst = np.flatnonzero(rna_y == y)
                    if not len(src) or not len(dst):
                        metadata["transport"][str(y)] = {"status": "empty_block"}
                        continue
                    forbidden = np.asarray([[mri_ids[i] == rna_ids[j] for j in dst] for i in src])
                    if method == "random_class_matched_targets":
                        for i, row in enumerate(src):
                            allowed = dst[~forbidden[i]]
                            if len(allowed):
                                j = rng.choice(allowed)
                                targets[row], mask[row], confidence[row] = bank[j], bank_mask[j], 1
                        metadata["transport"][str(y)] = {"status": "same_class_random_control"}
                    else:
                        result = PartialTransport(
                            config.experiments.transport_mass,
                            config.experiments.max_edges,
                            config.experiments.min_shared_pathways,
                        ).build(
                            prediction[src],
                            prediction_mask[src],
                            bank[dst],
                            bank_mask[dst],
                            weights,
                            forbidden,
                        )
                        targets[src], mask[src], confidence[src] = (
                            result.targets,
                            result.valid,
                            result.confidence,
                        )
                        metadata["transport"][str(y)] = result.diagnostics
            if method == "no_true_pair_supervision":
                mask[paired] = False
                confidence[paired] = 0
    elif active_method:
        metadata["unavailable_reason"] = "zero_exposed_anchors"
    if (
        method in {"class_prototype", "random_targets"}
        and len(exposed)
        and "unavailable_reason" not in metadata
    ):
        # Prespecified paired controls match the supervised rows/coefficient of paired_residual_only.
        active = score_mask.any(0)
        weights = active / max(active.sum(), 1)
        mask[:] = False
        mask[exposed] = active
        confidence[:] = 0
        confidence[exposed] = 1
        if method == "class_prototype":
            targets = residual.means[mri_y].copy()
        else:
            std = np.sqrt(np.where(bank_mask, bank**2, 0).sum(0) / np.maximum(bank_mask.sum(0), 1))
            targets = (
                np.stack(
                    [
                        np.random.default_rng(
                            np.random.SeedSequence([seed, int(object_hash(pid)[:8], 16), 912])
                        ).normal(size=50)
                        for pid in mri_ids
                    ]
                )
                * std
            )
        metadata["control_matching"] = (
            "exposed anchors only, same MRI rows/head/lambda_pair as paired_residual_only; no utility gating"
        )
    metadata["effective_pathways"] = float(1 / (weights @ weights)) if weights.any() else 0.0
    metadata["weights"] = weights
    metadata["active_pathways"] = int((weights > 0).sum())
    metadata["key"] = object_hash(
        {
            "method": method,
            "seed": seed,
            "config": config.as_dict(),
            "metadata": {k: v for k, v in metadata.items() if k != "transport"},
            "raw": array_hash(raw),
            "raw_mask": array_hash(raw_mask),
            "features": array_hash(features),
            "implementation_hash": implementation_hash(),
        }
    )
    return TargetBank(
        targets, mask, confidence, paired, weights, clean_scores, clean_mask, transform, residual, metadata
    )
