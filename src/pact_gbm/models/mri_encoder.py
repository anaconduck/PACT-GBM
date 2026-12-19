from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torchvision.models import resnet18

from pact_gbm.config import ModelConfig
from pact_gbm.exceptions import DataError, ResourceError
from pact_gbm.utils.hashing import file_hash


class MRIRepresentation(NamedTuple):
    v: torch.Tensor
    slice_attention: torch.Tensor
    pooled: torch.Tensor


def contrast_descriptors(images: torch.Tensor) -> torch.Tensor:
    """32 slice descriptors on prepared RAS images. No segmentation or learned thresholds."""
    x = images.float()
    t1, enhanced, t2, flair = x.unbind(1)
    support = (t1 != 0) & (enhanced != 0) & (t2 != 0) & (flair != 0)
    # Approximate left-right asymmetry across the first in-plane (RAS) axis.
    paired = support & support.flip(-2)
    signals = torch.stack(
        (
            enhanced - t1,
            flair - t2,
            enhanced,
            flair,
            (enhanced - enhanced.flip(-2)).abs(),
            (flair - flair.flip(-2)).abs(),
            (t2 - t2.flip(-2)).abs(),
            (t1 - t1.flip(-2)).abs(),
        ),
        dim=1,
    )
    mask = torch.cat([m[:, None].expand(-1, 4, -1, -1) for m in (support, paired)], dim=1)
    signals = torch.where(mask, signals.clamp(-6, 6), 0.0)
    count = mask.sum((-2, -1)).clamp_min(1)

    def avg(t):
        return t.sum((-2, -1)) / count

    return torch.cat(
        [
            avg(signals),
            avg(signals.square()).clamp_min(1e-12).sqrt() * mask.any((-2, -1)),
            avg((signals > 1.5).float()),
            avg((signals > 2.5).float()),
        ],
        dim=1,
    )


class MRIEncoder(nn.Module):
    def __init__(self, config: ModelConfig, weights: Path | None = None, synthetic: bool = False):
        super().__init__()
        self.config = config
        backbone = resnet18(weights=None)
        if not synthetic:
            if weights is None or not weights.is_file():
                raise DataError(
                    "Research extraction requires a supplied local ImageNet ResNet18 checkpoint; no download/random fallback"
                )
            if file_hash(weights) != config.weights_sha256:
                raise DataError("Pretrained checkpoint SHA256 mismatch")
            backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        rgb = backbone.conv1.weight.detach()
        backbone.conv1 = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            backbone.conv1.weight.copy_(torch.cat([rgb, rgb.mean(1, keepdim=True)], 1) * 0.75)
        backbone.fc = nn.Identity()
        self.backbone = backbone.requires_grad_(False).eval()
        width = config.feature_width
        if config.standardize_features:
            self.register_buffer("feature_mean", torch.zeros(width))
            self.register_buffer("feature_scale", torch.ones(width))
        self.projection = nn.Sequential(nn.Linear(width, 12), nn.Tanh())
        self.attention = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1, bias=False))
        if config.feature_set != "final":
            self.feature_dropout = nn.Dropout(config.dropout)
            if config.feature_set == "multiscale_contrast":
                # Give the compact contrast branch its own projection before the shared bottleneck.
                self.contrast_head = nn.Linear(64, 12, bias=False)

    def slice_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.feature_set == "final":
            return self.backbone(x)
        net = self.backbone
        a = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
        b = net.layer2(a)
        c = net.layer3(b)
        d = net.layer4(c)
        pooled = [net.avgpool(layer).flatten(1).float() for layer in (d, b, c)]
        if self.config.feature_set == "multiscale_contrast":
            pooled.append(contrast_descriptors(x))
        return torch.cat(pooled, dim=1)

    @torch.no_grad()
    def fit_features(self, features: torch.Tensor) -> None:
        """Estimate channel statistics only from the current classifier fit patients."""
        if not self.config.standardize_features:
            return
        if (
            features.ndim != 3
            or features.shape[1:] != (16, self.config.feature_width)
            or not len(features)
            or not features.isfinite().all()
        ):
            raise DataError(f"Expected finite training features [N,16,{self.config.feature_width}]")
        sd, mean = torch.std_mean(features.double(), dim=(0, 1), correction=0)
        self.feature_mean.copy_(mean)
        self.feature_scale.copy_(torch.where(sd > 1e-6, sd, torch.ones_like(sd)))

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 5 or tuple(images.shape[1:]) != (16, 4, 224, 224) or not images.is_floating_point():
            raise DataError("Images must be floating [B,16,4,224,224]")
        if not torch.isfinite(images).all():
            raise DataError("Nonfinite image input")
        device = next(self.backbone.parameters()).device
        flat = images.reshape(-1, 4, 224, 224)
        chunks = []
        chunk_size = self.config.extraction_chunk
        offset = 0
        with torch.inference_mode():
            while offset < len(flat):
                x = flat[offset : offset + chunk_size].to(device).float()
                if device.type == "cuda" and not torch.cuda.is_bf16_supported():
                    raise DataError(
                        "Configured CUDA bf16 is unsupported; explicitly select CPU or a supported environment"
                    )
                try:
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        features = self.slice_features(x)
                    if (
                        device.type == "cuda"
                        and torch.cuda.max_memory_allocated() > self.config.memory_cap_gib * 2**30
                    ):
                        raise ResourceError(
                            "Extraction exceeded configured CUDA memory cap; lower extraction_chunk explicitly"
                        )
                except torch.cuda.OutOfMemoryError as error:
                    raise ResourceError(
                        "CUDA OOM during frozen extraction; reduce extraction_chunk and retry"
                    ) from error
                chunks.append(features.float().cpu())
                offset += len(x)
            cached = torch.cat(chunks).reshape(len(images), 16, self.config.feature_width)
        # Convert inference tensor to an ordinary tensor outside inference_mode.
        return cached.clone()

    def encode_cached(self, features: torch.Tensor) -> MRIRepresentation:
        if features.ndim != 3 or tuple(features.shape[1:]) != (16, self.config.feature_width):
            raise DataError(f"Cached features must be [B,16,{self.config.feature_width}]")
        if not torch.isfinite(features).all():
            raise DataError("Nonfinite cached features")
        slices = features.float()
        if self.config.standardize_features:
            slices = ((slices - self.feature_mean) / self.feature_scale).clamp(-6, 6)
        alpha = torch.softmax(self.attention(slices).squeeze(-1).float(), dim=1)
        if self.config.feature_set != "final":
            # Retain a uniform component when attention concentrates on a single slice.
            alpha = 0.5 * alpha + 0.5 / slices.shape[1]
        pooled = (alpha.unsqueeze(-1) * slices).sum(dim=1)
        if self.config.feature_set == "final":
            return MRIRepresentation(self.projection(pooled), alpha, pooled)
        logits = self.projection[0](self.feature_dropout(pooled))
        if self.config.feature_set == "multiscale_contrast":
            contrast = slices[:, :, -32:]
            summary = torch.cat([contrast.mean(1), contrast.amax(1)], dim=1)
            logits = logits + self.contrast_head(self.feature_dropout(summary))
        return MRIRepresentation(torch.tanh(logits), alpha, pooled)
