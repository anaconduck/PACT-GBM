import torch
from torch import nn

from pact_gbm.exceptions import DataError


class PathwayEncoder(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(50, 12), nn.Tanh())

    def forward(self, scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if (
            scores.ndim != 2
            or scores.shape[1] != 50
            or valid_mask.shape != scores.shape
            or valid_mask.dtype != torch.bool
        ):
            raise DataError("Pathway encoder requires scores[B,50] and boolean mask[B,50]")
        if not torch.isfinite(scores[valid_mask]).all():
            raise DataError("Valid pathway measurements must be finite")
        return self.layers(torch.where(valid_mask, scores, 0).float())
