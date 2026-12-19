import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pact_gbm.config import Config
from pact_gbm.data.datasets import load_features
from pact_gbm.data.feature_cache import choose_device
from pact_gbm.data.manifests import read_manifest
from pact_gbm.data.samplers import epoch_indices
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.exceptions import DataError, ResourceError
from pact_gbm.losses.classification import class_weights, classification_loss
from pact_gbm.losses.composite import transfer_loss
from pact_gbm.losses.distillation import distillation_loss
from pact_gbm.models.registry import build_model
from pact_gbm.models.spatial import SPATIAL_SETS, eligible
from pact_gbm.training.branch_weights import batch_factor, branch_plan
from pact_gbm.training.calibration import calibrated_probabilities, fit_temperature
from pact_gbm.training.checkpoints import load_checkpoint, restore_rng, save_checkpoint
from pact_gbm.training.distillation import teacher_oof
from pact_gbm.training.runtime import measured, parameter_counts
from pact_gbm.transfer.target_bank import build_targets
from pact_gbm.utils.hashing import file_hash, implementation_hash, object_hash
from pact_gbm.utils.io import atomic_path, read_json, save_npz, write_json
from pact_gbm.utils.reproducibility import artifact_provenance, environment_report, seed_everything


def predict(model, features: np.ndarray, device: torch.device, batch_size: int = 16) -> np.ndarray:
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            output = model.predict_mri(
                features=torch.tensor(features[start : start + batch_size], device=device)
            )
            result.append(output["logits"].float().cpu().numpy())
    return np.concatenate(result)


def forward_training(model, batch: dict, device: torch.device) -> dict:
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise DataError("CUDA training requires bf16 support; explicitly select CPU otherwise")
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model.forward_train(batch)


def predict_genes(
    model, scores: np.ndarray, mask: np.ndarray, device: torch.device, batch_size: int
) -> np.ndarray:
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(scores), batch_size):
            output = model.forward_train(
                {
                    "scores": torch.tensor(
                        scores[start : start + batch_size], dtype=torch.float32, device=device
                    ),
                    "mask": torch.tensor(mask[start : start + batch_size], device=device),
                }
            )
            result.append(output["logits"].float().cpu().numpy())
    return np.concatenate(result)


def mask_training_features(features, fit_mean, seed, epoch, step, *, spatial=False):
    """Replace two slices and 10% of channels in training only, independently of model RNG."""
    rng = np.random.default_rng([seed, epoch, step, 1597])
    if spatial:
        support = features[:, :, -1:]
        valid = eligible(support.squeeze(-1)).unsqueeze(-1)
        features, fit_mean = features[:, :, :-1], fit_mean[:-1]
        average = (features * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True)
    else:
        average = features.mean(dim=1, keepdim=True)
    n, slices, width = features.shape
    positions = rng.random((n, slices)).argsort(axis=1)[:, :2]
    mask = np.zeros((n, slices), dtype=bool)
    mask[np.arange(n)[:, None], positions] = True
    x = torch.where(
        torch.as_tensor(mask, device=features.device).unsqueeze(-1),
        average,
        features,
    )
    channels = torch.as_tensor(rng.random((n, 1, width)) < 0.10, device=features.device)
    masked = torch.where(channels, fit_mean, x)
    return torch.cat([masked, support], dim=-1) if spatial else masked


def train_one_epoch(
    model,
    optimizer,
    config: Config,
    seed: int,
    epoch: int,
    ids: list[str],
    labels: np.ndarray,
    features: np.ndarray,
    rna_ids: list[str],
    rna_y: np.ndarray,
    bank,
    device,
    kd_logits: np.ndarray | None = None,
    kd_valid: np.ndarray | None = None,
) -> dict:
    model.train()
    image_only = epoch < config.training.image_only_epochs and model.method != "gene_only"
    mri_batches = epoch_indices(len(ids), config.training.batch_size, seed, epoch)
    gene_batches = (
        [] if image_only else epoch_indices(len(rna_ids), config.training.batch_size, seed, epoch, 1)
    )
    lookup = {p: i for i, p in enumerate(rna_ids)}
    partners = np.asarray([lookup.get(p, -1) for p in ids], dtype=int)
    drop = np.random.default_rng([seed, epoch, 814]).random(len(ids)) < config.training.mask_probability
    partners[drop] = -1
    weights = torch.tensor(class_weights(labels), dtype=torch.float32, device=device)
    smoothing = config.experiments.label_smoothing if model.method == "label_smoothing" else 0.0
    plan = None
    if (
        config.training.balance_branches
        and not image_only
        and model.method not in {"mri_only", "label_smoothing", "generic_paired_kd", "gene_only"}
    ):
        plan = branch_plan(ids, labels, rna_ids, rna_y)
        if drop.any():
            raise DataError("Branch balancing requires all measured fit pairs")
        # Spread RNA across the same number of updates as MRI. No extra RNA-only optimizer step.
        gene_batches = np.array_split(np.concatenate(gene_batches), len(mri_batches))
        if any(not len(batch) for batch in gene_batches):
            raise DataError("Insufficient RNA to populate MRI updates")
        branch_weights = {name: weights.new_tensor(item["weights"]) for name, item in plan.items()}

    def branch_ce(name, logits, truth):
        if plan is None:
            return classification_loss(logits, truth, weights, smoothing)
        ce = classification_loss(logits, truth, branch_weights[name], smoothing)
        return ce * batch_factor(plan[name], len(truth), len(mri_batches))

    totals = {
        k: []
        for k in ["loss", "ce_mri", "ce_gene", "ce_joint", "pair", "unpaired", "grad_norm", "router_entropy"]
    }
    for step in range(max(len(mri_batches), len(gene_batches))):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        if step < len(mri_batches) and model.method != "gene_only":
            idx = mri_batches[step]
            x = torch.tensor(features[idx], device=device)
            if config.training.regularized:
                x = mask_training_features(
                    x,
                    model.mri.feature_mean,
                    seed,
                    epoch,
                    step,
                    spatial=config.model.feature_set in SPATIAL_SETS,
                )
            y = torch.tensor(labels[idx], device=device)
            output = forward_training(model, {"features": x}, device)
            ce = branch_ce("mri", output["logits"], y)
            losses.append(ce)
            totals["ce_mri"].append(float(ce.detach()))
            if image_only:
                # No optimizer state or weight decay for inactive RNA and auxiliary parameters.
                totals["pair"].append(0.0)
                totals["unpaired"].append(0.0)
            else:
                aux, lp, lu = transfer_loss(
                    output["aux"],
                    torch.tensor(bank.targets[idx], dtype=torch.float32, device=device),
                    torch.tensor(bank.mask[idx], device=device),
                    torch.tensor(bank.weights, dtype=torch.float32, device=device),
                    torch.tensor(bank.confidence[idx], dtype=torch.float32, device=device),
                    torch.tensor(bank.paired[idx], device=device),
                    epoch - config.training.image_only_epochs,
                    config.training.auxiliary_ramp,
                    config.training.lambda_pair,
                    config.training.lambda_unpaired,
                )
                losses.append(aux)
                totals["pair"].append(float(lp.detach()))
                totals["unpaired"].append(float(lu.detach()))
            if "fusion" in output and output["fusion"].router_v is not None:
                router = output["fusion"].router_v
                totals["router_entropy"].append(
                    float(-(router * router.clamp_min(1e-12).log()).sum(1).mean().detach())
                )
            if not image_only and kd_logits is not None:
                use = kd_valid[idx]
                if use.any():
                    losses.append(
                        config.training.kd_weight
                        * distillation_loss(
                            output["logits"][torch.tensor(use, device=device)],
                            torch.tensor(kd_logits[idx][use], device=device),
                            config.training.kd_temperature,
                        )
                    )
            if not image_only and model.method not in {"mri_only", "label_smoothing", "generic_paired_kd"}:
                use = partners[idx] >= 0
                if use.any():
                    gi = partners[idx][use]
                    joint = forward_training(
                        model,
                        {
                            "features": x[torch.tensor(use, device=device)],
                            "scores": torch.tensor(bank.scores[gi], dtype=torch.float32, device=device),
                            "mask": torch.tensor(bank.score_mask[gi], device=device),
                        },
                        device,
                    )
                    ce = branch_ce("joint", joint["logits"], y[torch.tensor(use, device=device)])
                    losses.append(ce)
                    totals["ce_joint"].append(float(ce.detach()))
        if step < len(gene_batches) and model.method not in {
            "mri_only",
            "label_smoothing",
            "generic_paired_kd",
        }:
            # Keep each forward within the configured batch size even when RNA outnumbers MRI.
            group = gene_batches[step]
            parts = []
            for start in range(0, len(group), config.training.batch_size):
                gi = group[start : start + config.training.batch_size]
                output = forward_training(
                    model,
                    {
                        "scores": torch.tensor(bank.scores[gi], dtype=torch.float32, device=device),
                        "mask": torch.tensor(bank.score_mask[gi], device=device),
                    },
                    device,
                )
                parts.append(branch_ce("gene", output["logits"], torch.tensor(rna_y[gi], device=device)))
            ce = sum(parts)
            losses.append(ce)
            totals["ce_gene"].append(float(ce.detach()))
        if not losses:
            continue
        loss = sum(losses)
        if not torch.isfinite(loss):
            raise DataError("Nonfinite training loss; checkpoint not accepted")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.training.grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        if device.type == "cuda" and torch.cuda.max_memory_allocated() > config.model.memory_cap_gib * 2**30:
            raise ResourceError(
                "Training exceeded configured CUDA memory cap; explicitly reduce patient microbatch without changing architecture"
            )
        totals["loss"].append(float(loss.detach()))
        totals["grad_norm"].append(float(norm))
    result = {k: float(np.mean(v)) if v else None for k, v in totals.items()}
    if plan is not None:
        # A minibatch without pairs contributes zero joint loss.
        result["ce_joint"] = float(sum(totals["ce_joint"]) / len(mri_batches))
    result["image_only_phase"] = image_only
    result["joint_skipped_no_partner"] = int((partners < 0).sum())
    return result


def train(config: Config, method: str, fold: int, seed: int, resume: bool = False) -> dict:
    seed_everything(seed)
    device = choose_device(config)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    records = {r["patient_id"]: r for r in read_manifest(config.derived / "manifests/patients.json")}
    splits = read_json(config.derived / "splits/splits.json")
    if fold < 0 or fold >= len(splits["folds"]):
        raise DataError(f"Fold {fold} is not present in the split manifest")
    split = splits["folds"][fold]
    ids, val_ids, test_ids, gene_ids = [
        split[k] for k in ["fit_ids", "validation_ids", "test_ids", "rna_fit_ids"]
    ]
    assert_disjoint(ids, val_ids, test_ids, splits["external_ids"])
    if set(gene_ids) & (set(val_ids) | set(test_ids) | set(splits["external_ids"])):
        raise DataError("Held-out RNA leaked into fit bank")
    expected_weights = None if config.synthetic else config.model.weights_sha256
    preprocessing_hash = object_hash(config.as_dict()["preprocessing"])
    features = load_features(records, ids, expected_weights, preprocessing_hash)
    val_features, test_features = (
        load_features(records, val_ids, expected_weights, preprocessing_hash),
        load_features(records, test_ids, expected_weights, preprocessing_hash),
    )
    y, val_y, test_y = [
        np.asarray([records[i]["label"] for i in group], dtype=np.int64) for group in [ids, val_ids, test_ids]
    ]
    expression_path = config.derived / "expression/pathways.npz"
    expression_meta = read_json(expression_path.with_suffix(".json"))
    if expression_meta.get("config_hash") != object_hash(config.as_dict()["data"]):
        raise DataError("Stale pathway cache configuration; run prepare before training")
    if expression_meta.get("pathways_hash") != file_hash(expression_path):
        raise DataError("Pathway cache integrity mismatch; run prepare before training")
    sources_path = config.derived / "manifests/resolved_sources.json"
    if sources_path.exists():
        sources = read_json(sources_path)
        for role, key in [("expression", "expression_hash"), ("hallmark", "gmt_hash")]:
            if sources.get(role) and file_hash(Path(sources[role])) != expression_meta.get(key):
                raise DataError(f"Changed raw {role} invalidates pathway cache; run audit and prepare")
    with np.load(expression_path) as obj:
        rna_lookup = {pid: i for i, pid in enumerate(obj["ids"].tolist())}
        if set(gene_ids) - rna_lookup.keys():
            raise DataError("Split references RNA not present in prepared pathways")
        indices = [rna_lookup[i] for i in gene_ids]
        raw, mask, gene_y = obj["scores"][indices], obj["mask"][indices], obj["labels"][indices]
        all_scores, all_masks = obj["scores"].copy(), obj["mask"].copy()
        if not np.isfinite(raw[mask]).all():
            raise DataError("Nonfinite observed pathway cache values")
        if any(records[pid]["label"] != int(label) for pid, label in zip(gene_ids, gene_y)):
            raise DataError(
                "Pathway cache diagnosis labels changed; rerun prepare and rebuild split if needed"
            )
    target_start = time.perf_counter()
    bank = build_targets(config, method, seed, ids, y, features, gene_ids, gene_y, raw, mask)
    keep = [gene_ids.index(pid) for pid in bank.metadata["rna_fit_ids"]]
    gene_ids = bank.metadata["rna_fit_ids"]
    raw, mask, gene_y = raw[keep], mask[keep], gene_y[keep]
    target_seconds = time.perf_counter() - target_start
    run = (
        config.path(config.output)
        / "runs"
        / method
        / f"fold_{fold}_seed_{seed}_anchors_{config.experiments.anchor_fraction:.2f}"
    )
    if (run / "run.json").exists() and not resume:
        raise DataError(f"Run already exists: {run}; use --resume or a separate output root")
    run.mkdir(parents=True, exist_ok=True)
    source_hashes = {pid: file_hash(Path(records[pid]["feature_path"])) for pid in ids + val_ids + test_ids}
    meta = {
        **artifact_provenance(),
        "config": config.as_dict(),
        "method": method,
        "fold": fold,
        "seed": seed,
        "synthetic": config.synthetic,
        "implementation_hash": implementation_hash(),
        "split": split,
        "split_hash": splits["hash"],
        "feature_hashes": source_hashes,
        "expression_fit_hash": object_hash({"ids": gene_ids, "scores": raw, "mask": mask}),
        "target_bank_hash": bank.metadata["key"],
        "target_seconds": target_seconds,
        "environment": environment_report(),
        "calibration": {"temperature": 1.0, "status": "disabled"},
    }
    meta["compatibility_key"] = object_hash(
        {
            k: meta[k]
            for k in [
                "config",
                "method",
                "fold",
                "seed",
                "split_hash",
                "feature_hashes",
                "expression_fit_hash",
                "target_bank_hash",
                "implementation_hash",
            ]
        }
    )
    if resume:
        load_checkpoint(run / "last.pt", meta["compatibility_key"])
    write_json(run / "targets.json", bank.metadata)
    save_npz(
        run / "targets.npz",
        targets=bank.targets,
        mask=bank.mask,
        confidence=bank.confidence,
        paired=bank.paired,
        weights=bank.weights,
    )
    model = build_model(config, method).to(device)
    if method == "gene_only":
        val_ids = [pid for pid in val_ids if pid in rna_lookup]
        test_ids = [pid for pid in test_ids if pid in rna_lookup]
        val_y, test_y = [
            np.asarray([records[pid]["label"] for pid in group], dtype=np.int64)
            for group in [val_ids, test_ids]
        ]
        if len(set(val_y)) != 2 or not len(test_y):
            raise DataError(
                "gene_only evaluation unavailable: held-out observed RNA lacks sufficient class support"
            )
        vi, ti = [rna_lookup[pid] for pid in val_ids], [rna_lookup[pid] for pid in test_ids]
        val_scores, val_mask = bank.transform.transform(all_scores[vi], all_masks[vi])
        test_scores, test_mask = bank.transform.transform(all_scores[ti], all_masks[ti])
        meta["inference_modality"] = "observed_RNA_only"

    def validation_logits():
        return (
            predict_genes(model, val_scores, val_mask, device, config.training.batch_size)
            if method == "gene_only"
            else predict(model, val_features, device, config.training.batch_size)
        )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
    )

    def schedule(epoch):
        if epoch < config.training.warmup:
            return (epoch + 1) / max(config.training.warmup, 1)
        progress = (epoch - config.training.warmup) / max(
            1, config.training.max_epochs - config.training.warmup
        )
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    kd_logits = kd_valid = None
    if method == "generic_paired_kd":
        teacher_start = time.perf_counter()
        kd_logits, kd_valid, teacher_audit = teacher_oof(
            config, seed, features, ids, y, gene_ids, raw, mask, device
        )
        meta["teacher"] = {
            "runs": len(teacher_audit),
            "seconds": time.perf_counter() - teacher_start,
            "folds": teacher_audit,
        }
        save_npz(run / "teacher_oof.npz", logits=kd_logits, valid=kd_valid)
    best_score, best_loss, best_epoch, stale, start = -math.inf, math.inf, -1, 0, 0
    history = []
    if resume:
        checkpoint = load_checkpoint(run / "last.pt", meta["compatibility_key"])
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        restore_rng(checkpoint["rng"])
        start = checkpoint["epoch"] + 1
        previous = checkpoint["metadata"]
        best_score, best_loss, best_epoch, stale = [
            previous[k] for k in ["best_score", "best_loss", "best_epoch", "stale"]
        ]
        history = read_json(run / "history.json")
    with measured(device) as runtime:
        for epoch in range(start, config.training.max_epochs):
            losses = train_one_epoch(
                model,
                optimizer,
                config,
                seed,
                epoch,
                ids,
                y,
                features,
                gene_ids,
                gene_y,
                bank,
                device,
                kd_logits,
                kd_valid,
            )
            logits = validation_logits()
            metrics = classification_metrics(
                val_y, calibrated_probabilities(logits, {"temperature": 1.0})[:, 1]
            )
            score, val_loss = metrics["auroc"], metrics["log_loss"]
            if score is None:
                raise DataError("Internal validation AUROC undefined; invalid split")
            scheduler.step()
            history.append(
                {"epoch": epoch, "training": losses, "validation": metrics, "lr": scheduler.get_last_lr()[0]}
            )
            improved = score > best_score or (score == best_score and val_loss < best_loss)
            if improved:
                best_score, best_loss, best_epoch, stale = score, val_loss, epoch, 0
            else:
                stale += 1
            meta.update(best_score=best_score, best_loss=best_loss, best_epoch=best_epoch, stale=stale)
            if improved:
                save_checkpoint(run / "best.pt", model, optimizer, scheduler, epoch, meta)
            save_checkpoint(run / "last.pt", model, optimizer, scheduler, epoch, meta)
            write_json(run / "history.json", history)
            if stale >= config.training.patience:
                break
    best = load_checkpoint(run / "best.pt")
    model.load_state_dict(best["model"])
    val_logits = validation_logits()
    if config.training.temperature_calibration:
        meta["calibration"] = fit_temperature(val_logits, val_y)
    write_json(run / "calibration.json", meta["calibration"])
    test_logits = (
        predict_genes(model, test_scores, test_mask, device, config.training.batch_size)
        if method == "gene_only"
        else predict(model, test_features, device, config.training.batch_size)
    )
    checkpoint_hash = file_hash(run / "best.pt")
    predictions = prediction_frame(test_ids, test_y, test_logits, meta, checkpoint_hash, "internal")
    with atomic_path(run / "predictions_internal.csv") as tmp:
        predictions.to_csv(tmp, index=False)
    result = {
        **meta,
        "run_dir": str(run),
        "checkpoint_hash": checkpoint_hash,
        "runtime": runtime,
        "parameters": parameter_counts(model),
        "epochs_completed": len(history),
        "feature_cache_bytes": sum(
            Path(records[pid]["feature_path"]).stat().st_size for pid in ids + val_ids + test_ids
        ),
        "fit_mri_patients": len(ids),
        "fit_rna_patients": len(gene_ids),
        "fit_anchor_patients": int(bank.paired.sum()),
        "metrics_uncalibrated": classification_metrics(test_y, predictions.probability.to_numpy()),
        "metrics_calibrated": classification_metrics(test_y, predictions.probability_calibrated.to_numpy()),
    }
    write_json(run / "run.json", result)
    if method != "gene_only":
        from pact_gbm.evaluation.genomic_fidelity import evaluation_residual_predictions, genomic_fidelity

        paired_ids = [pid for pid in test_ids if pid in rna_lookup]
        if paired_ids:
            ti = [test_ids.index(pid) for pid in paired_ids]
            ri = [rna_lookup[pid] for pid in paired_ids]
            observed, observed_mask = bank.transform.transform(all_scores[ri], all_masks[ri])
            residual_targets, residual_mask = bank.residual.transform(observed, test_y[ti], observed_mask)
            aux_predictions = []
            privileged_logits = []
            model.eval()
            with torch.no_grad():
                for start in range(0, len(ti), config.training.batch_size):
                    group = ti[start : start + config.training.batch_size]
                    x = torch.tensor(test_features[group], device=device)
                    aux_predictions.append(model.forward_train({"features": x})["aux"].float().cpu().numpy())
                    if method not in {"mri_only", "label_smoothing", "generic_paired_kd"}:
                        privileged_logits.append(
                            model.forward_train(
                                {
                                    "features": x,
                                    "scores": torch.tensor(
                                        observed[start : start + len(group)],
                                        dtype=torch.float32,
                                        device=device,
                                    ),
                                    "mask": torch.tensor(
                                        observed_mask[start : start + len(group)], device=device
                                    ),
                                }
                            )["logits"]
                            .float()
                            .cpu()
                            .numpy()
                        )
            with np.load(expression_path) as obj:
                names = obj["names"].tolist()
            trained_aux = method not in {
                "mri_only",
                "label_smoothing",
                "generic_paired_kd",
                "adapted_mm_moe",
                "adapted_mm_ef",
                "adapted_mm_lf",
                "label_smoothing",
            }
            if trained_aux:
                predicted_residual = evaluation_residual_predictions(
                    np.concatenate(aux_predictions), test_y[ti], bank.residual.means, method
                )
                fidelity = genomic_fidelity(
                    predicted_residual, residual_targets, residual_mask, bank.weights, names
                )
                write_json(run / "genomic_fidelity.json", fidelity)
            if privileged_logits:
                joint_logits = np.concatenate(privileged_logits)
                joint_frame = prediction_frame(
                    paired_ids,
                    test_y[ti],
                    joint_logits,
                    meta,
                    checkpoint_hash,
                    "internal_true_paired_privileged",
                )
                with atomic_path(run / "predictions_privileged.csv") as tmp:
                    joint_frame.to_csv(tmp, index=False)
    return result


def prediction_frame(
    ids: list[str], labels: np.ndarray, logits: np.ndarray, metadata: dict, checkpoint_hash: str, cohort: str
) -> pd.DataFrame:
    raw = calibrated_probabilities(logits, {"temperature": 1.0})[:, 1]
    calibrated = calibrated_probabilities(logits, metadata["calibration"])[:, 1]
    return pd.DataFrame(
        {
            "patient_id": ids,
            "label": labels,
            "logit_0": logits[:, 0],
            "logit_1": logits[:, 1],
            "probability": raw,
            "probability_calibrated": calibrated,
            "fold": metadata["fold"],
            "seed": metadata["seed"],
            "method": metadata["method"],
            "cohort": cohort,
            "calibration_state": metadata["calibration"]["status"],
            "checkpoint_hash": checkpoint_hash,
            "synthetic": metadata["synthetic"],
        }
    )
