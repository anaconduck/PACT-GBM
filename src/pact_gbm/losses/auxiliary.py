import torch


def auxiliary_loss(predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
                   weights: torch.Tensor, confidence: torch.Tensor | None = None) -> torch.Tensor:
    targets, weights, mask = targets.detach(), weights.detach(), mask.detach()
    valid = mask & torch.isfinite(targets) & (weights[None, :] > 0)
    effective = valid.float()*weights[None, :]
    denom = effective.sum(1)
    clean = torch.where(valid, targets, torch.zeros_like(targets))
    distance = (effective*(predictions.float()-clean.float()).square()).sum(1)/denom.clamp_min(1e-12)
    row_weight = (denom > 0).float()
    if confidence is not None:
        row_weight = row_weight*confidence.detach().float()
    # Empty auxiliary batches remain differentiable and contribute exactly zero.
    return (distance*row_weight).sum()/row_weight.sum().clamp_min(1e-12)
