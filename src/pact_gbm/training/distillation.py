import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from pact_gbm.data.pathway_scoring import FoldPathwayTransform
from pact_gbm.data.samplers import epoch_indices
from pact_gbm.exceptions import UnavailableError
from pact_gbm.losses.classification import class_weights, classification_loss
from pact_gbm.models.pact import PACTModel


def teacher_oof(
    config,
    seed: int,
    features: np.ndarray,
    mri_ids: list[str],
    labels: np.ndarray,
    rna_ids: list[str],
    raw: np.ndarray,
    raw_mask: np.ndarray,
    device: torch.device,
) -> tuple:
    lookup = {pid: i for i, pid in enumerate(rna_ids)}
    anchor = np.asarray([i for i, pid in enumerate(mri_ids) if pid in lookup])
    if min(np.bincount(labels[anchor], minlength=2)) < config.experiments.inner_folds:
        raise UnavailableError("generic_paired_kd unavailable: insufficient true anchors for OOF teachers")
    logits = np.zeros((len(mri_ids), 2), dtype=np.float32)
    valid = np.zeros(len(mri_ids), dtype=bool)
    audit = []
    splitter = StratifiedKFold(config.experiments.inner_folds, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(splitter.split(anchor, labels[anchor])):
        train, test = anchor[tr], anchor[te]
        gene_train = [lookup[mri_ids[i]] for i in train]
        gene_test = [lookup[mri_ids[i]] for i in test]
        transform = FoldPathwayTransform().fit(
            [mri_ids[i] for i in train], raw[gene_train], raw_mask[gene_train]
        )
        scores, mask = transform.transform(raw, raw_mask)
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(seed + 1000 + fold)
            teacher = PACTModel(
                config.model, config.path(config.model.weights), "adapted_mm_moe", config.synthetic
            ).to(device)
            teacher.mri.fit_features(torch.from_numpy(features[train]))
            optimizer = torch.optim.AdamW(
                [p for p in teacher.parameters() if p.requires_grad],
                lr=config.training.lr,
                weight_decay=config.training.weight_decay,
            )
            cw = torch.tensor(class_weights(labels[train]), dtype=torch.float32, device=device)
            for epoch in range(config.training.teacher_epochs):
                teacher.train()
                for local in epoch_indices(len(train), config.training.batch_size, seed + fold, epoch):
                    indices = train[local]
                    gi = [lookup[mri_ids[i]] for i in indices]
                    batch = {
                        "features": torch.tensor(features[indices], device=device),
                        "scores": torch.tensor(scores[gi], dtype=torch.float32, device=device),
                        "mask": torch.tensor(mask[gi], device=device),
                    }
                    optimizer.zero_grad(set_to_none=True)
                    output = teacher.forward_train(batch)
                    loss = classification_loss(
                        output["logits"], torch.tensor(labels[indices], device=device), cw
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(teacher.parameters(), config.training.grad_clip)
                    optimizer.step()
            teacher.eval()
            with torch.no_grad():
                for start in range(0, len(test), config.training.batch_size):
                    idx = test[start : start + config.training.batch_size]
                    gi = gene_test[start : start + config.training.batch_size]
                    output = teacher.forward_train(
                        {
                            "features": torch.tensor(features[idx], device=device),
                            "scores": torch.tensor(scores[gi], dtype=torch.float32, device=device),
                            "mask": torch.tensor(mask[gi], device=device),
                        }
                    )
                    logits[idx] = output["logits"].float().cpu().numpy()
                    valid[idx] = True
            audit.append(
                {
                    "fold": fold,
                    "train_ids": [mri_ids[i] for i in train],
                    "heldout_ids": [mri_ids[i] for i in test],
                    "transform_fit_ids": transform.ids,
                    "epochs": config.training.teacher_epochs,
                    "feature_fit_ids": [mri_ids[i] for i in train]
                    if config.model.standardize_features
                    else [],
                    "selection": "prespecified_fixed_teacher_budget_no_heldout_selection",
                }
            )
    return logits, valid, audit
