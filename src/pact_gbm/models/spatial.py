"""Local MRI summaries from prepared RAS slices. No outcome or tumour masks."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pact_gbm.exceptions import DataError
from pact_gbm.models.mri_encoder import MRIEncoder, MRIRepresentation, contrast_descriptors

PATCH_SIZES = (14, 28)
LOCAL_WIDTH = 96
BASE_WIDTH = 928
MIN_SUPPORT = 0.08
SPATIAL_SETS = ("spatial", "spatial_focus")


def local_descriptors(images: torch.Tensor) -> torch.Tensor:
    """12 maps x 2 moments x 2 summaries x 2 scales, plus foreground fraction."""
    if (
        images.ndim != 4
        or images.shape[1] != 4
        or min(images.shape[2:]) < max(PATCH_SIZES)
        or not images.is_floating_point()
        or not torch.isfinite(images).all()
    ):
        raise DataError("Expected finite [slices,4,H,W] MRI for spatial features")
    with torch.autocast(images.device.type, enabled=False):
        x = images.float().clamp(-6, 6)
        support = (x != 0).all(1, keepdim=True)
        bilateral = support & support.flip(-2)
        t1, gd, t2, flair = x.unbind(1)
        delta = gd - t1
        derived = torch.stack([delta, flair - t2, delta.relu() * gd.relu(), delta.relu() * flair.relu()], 1)
        maps = torch.cat([x, derived, (x - x.flip(-2)).abs()], 1)
        masks = torch.cat([support.expand(-1, 8, -1, -1), bilateral.expand(-1, 4, -1, -1)], 1)
        maps = torch.where(masks, maps, 0.0)
        fields = torch.cat([maps, maps.square(), masks.float()], 1)
        values = []
        for size in PATCH_SIZES:
            # Half-overlapping windows. Normalize by observed foreground area only.
            raw, sq, frac = F.avg_pool2d(fields, size, stride=size // 2).flatten(2).chunk(3, dim=1)
            scale = frac.clamp_min(1e-6)
            mean = raw / scale
            sd = (sq / scale - mean.square()).clamp_min(1e-8).sqrt()
            valid = frac >= 0.75
            for v in (mean, sd):
                count = valid.sum(-1).clamp_min(1)
                overall = torch.where(valid, v, 0.0).sum(-1) / count
                top = v.masked_fill(~valid, -torch.inf).topk(min(4, v.shape[-1]), dim=-1).values
                peaks = torch.where(torch.isfinite(top), top, 0.0).sum(-1) / count.clamp_max(4)
                values.extend((overall, peaks))
        return torch.cat([*values, support.float().mean((-2, -1))], 1)


def eligible(coverage):
    """Exclude tiny edge slices. Reject completely inadequate support."""
    if not torch.isfinite(coverage).all() or (coverage < 0).any() or (coverage > 1).any():
        raise DataError("Invalid MRI support fraction")
    mask = coverage >= MIN_SUPPORT
    if not mask.any(-1).all():
        raise DataError("No slice with adequate spatial support")
    return mask


def patient_descriptors(cfg, features):
    """Shared descriptors for reliability, transport, and the Ridge reference."""
    if cfg.model.feature_set not in SPATIAL_SETS:
        return features.mean(axis=1).astype(np.float64)
    valid = eligible(torch.from_numpy(features[:, :, -1])).numpy()
    data = features[:, :, :-1].astype(np.float64)
    return np.where(valid[:, :, None], data, 0.0).sum(1) / valid.sum(1, keepdims=True)


class SpatialEncoder(MRIEncoder):
    def __init__(self, config, weights=None, synthetic=False):
        super().__init__(config, weights, synthetic)
        # The last column is reserved for masking, never a classifier input.
        self.attention = nn.Sequential(
            nn.Linear(BASE_WIDTH + LOCAL_WIDTH, 32), nn.Tanh(), nn.Linear(32, 1, bias=False)
        )
        self.projection = nn.Sequential(nn.Linear(BASE_WIDTH, 12), nn.Tanh())
        self.local_head = nn.Linear(2 * LOCAL_WIDTH, 12, bias=False)

    def slice_features(self, x):
        # The parent emits the first 896 frozen channels for both spatial variants.
        return torch.cat([super().slice_features(x), contrast_descriptors(x), local_descriptors(x)], 1)

    def _valid(self, features):
        if (
            features.ndim != 3
            or features.shape[1:] != (16, self.config.feature_width)
            or not len(features)
            or not torch.isfinite(features).all()
        ):
            raise DataError("Expected finite spatial features [N,16,1025]")
        return eligible(features[:, :, -1])

    @torch.no_grad()
    def fit_features(self, features):
        valid = self._valid(features)
        data = features[:, :, :-1][valid].double()
        sd, mean = torch.std_mean(data, dim=0, correction=0)
        self.feature_mean[:-1].copy_(mean)
        self.feature_scale[:-1].copy_(torch.where(sd > 1e-6, sd, torch.ones_like(sd)))

    def encode_cached(self, features):
        valid = self._valid(features)
        x = ((features[:, :, :-1].float() - self.feature_mean[:-1]) / self.feature_scale[:-1]).clamp(-6, 6)
        score = self.attention(x).squeeze(-1).float().masked_fill(~valid, -torch.inf)
        uniform = valid.float() / valid.sum(1, keepdim=True)
        alpha = (uniform + score.softmax(1)) * 0.5
        pooled = (x * alpha.unsqueeze(-1)).sum(1)
        local = x[:, :, BASE_WIDTH:]
        top = local.masked_fill(~valid.unsqueeze(-1), -torch.inf).topk(3, dim=1).values
        peaks = torch.where(torch.isfinite(top), top, 0.0).sum(1) / valid.sum(1, keepdim=True).clamp_max(3)
        summary = torch.cat([pooled[:, BASE_WIDTH:], peaks], 1)
        global_logits = self.projection[0](self.feature_dropout(pooled[:, :BASE_WIDTH]))
        local_logits = self.local_head(self.feature_dropout(summary))
        weight = 0.75 if self.config.feature_set == "spatial_focus" else 0.5
        return MRIRepresentation(
            torch.tanh((1 - weight) * global_logits + weight * local_logits), alpha, pooled
        )
