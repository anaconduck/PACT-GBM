from dataclasses import dataclass

import torch
from torch import nn

from pact_gbm.exceptions import DataError


@dataclass
class FusionOutput:
    logits: torch.Tensor
    zv: torch.Tensor
    zg: torch.Tensor
    router_v: torch.Tensor | None = None
    router_g: torch.Tensor | None = None


def mlp(dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(12, 12),
        nn.GELU(),
        nn.LayerNorm(12),
        nn.Dropout(dropout),
        nn.Linear(12, 12),
        nn.GELU(),
        nn.LayerNorm(12),
        nn.Dropout(dropout),
    )


class AdaptedMMMoE(nn.Module):
    def __init__(self, dropout: float = 0.1, kind: str = "moe"):
        super().__init__()
        self.kind = kind
        if kind == "moe":
            self.experts = nn.ModuleList([mlp(dropout), mlp(dropout)])
            self.router_v = nn.Linear(12, 2)
            self.router_g = nn.Linear(12, 2)
        elif kind == "lf":
            self.transform_v = nn.Sequential(nn.Linear(12, 12), nn.GELU(), nn.Dropout(dropout))
            self.transform_g = nn.Sequential(nn.Linear(12, 12), nn.GELU(), nn.Dropout(dropout))
        elif kind != "ef":
            raise DataError(f"Unknown fusion architecture {kind}")
        self.classifier = nn.Linear(26, 2)

    def forward(
        self,
        v: torch.Tensor | None = None,
        g: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
    ) -> FusionOutput:
        if v is None and g is None:
            raise DataError("Both modalities absent")
        reference = v if v is not None else g
        batch = len(reference)
        if reference.ndim != 2 or reference.shape[1] != 12:
            raise DataError("Fusion representations must have shape [B,12]")
        if v is not None and g is not None and v.shape != g.shape:
            raise DataError("MRI/gene batch mismatch")
        if modality_mask is None:
            modality_mask = reference.new_tensor([v is not None, g is not None]).expand(batch, 2)
        if (
            modality_mask.shape != (batch, 2)
            or ((modality_mask != 0) & (modality_mask != 1)).any()
            or (modality_mask.sum(1) == 0).any()
        ):
            raise DataError("Modality mask must be binary [B,2] with at least one present modality")
        if (v is None and modality_mask[:, 0].any()) or (g is None and modality_mask[:, 1].any()):
            raise DataError("Modality mask claims missing data are present")
        outputs, routers = [], []
        for index, value in enumerate([v, g]):
            router = None
            if value is None:
                output = torch.zeros_like(reference)
            elif self.kind == "moe":
                router = torch.softmax((self.router_v if index == 0 else self.router_g)(value).float(), dim=1)
                experts = torch.stack([expert(value) for expert in self.experts], dim=1)
                output = value + (router.unsqueeze(-1) * experts).sum(1)
            elif self.kind == "lf":
                output = (self.transform_v if index == 0 else self.transform_g)(value)
            else:
                output = value
            outputs.append(output * modality_mask[:, index : index + 1])
            routers.append(router)
        logits = self.classifier(torch.cat([*outputs, modality_mask.float()], dim=1))
        return FusionOutput(logits, *outputs, *routers)


class LogitFusion(nn.Module):
    """Mean of available modality logits, optionally conditioned on pathway tokens."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.image = nn.Linear(12, 2)
        self.expression = nn.Linear(12, 2)
        if kind == "dense_attention":
            self.identity = nn.Parameter(torch.randn(50, 12) * 0.02)
            self.value = nn.Linear(1, 12, bias=False)
            self.attention = nn.MultiheadAttention(12, 3, batch_first=True)

    def forward(self, v=None, g=None, batch=None):
        if v is None and g is None:
            raise DataError("Missing both modalities")
        if v is None:
            return FusionOutput(self.expression(g), torch.zeros_like(g), g)
        if g is None:
            return FusionOutput(self.image(v), v, torch.zeros_like(v))
        mask = batch["mask"]
        valid = mask.any(dim=1)
        if self.kind == "dense_attention":
            scores = torch.where(mask, batch["scores"], 0.0).float()
            tokens = self.identity + self.value(scores.unsqueeze(-1))
            # A fully masked softmax is undefined. Skip such rows.
            if valid.any():
                context, _ = self.attention(
                    v[valid, None, :],
                    tokens[valid],
                    tokens[valid],
                    key_padding_mask=~mask[valid],
                    need_weights=False,
                )
                update = torch.zeros_like(v)
                update[valid] = context[:, 0].to(v.dtype)
                v = v + update
        image_logits = self.image(v)
        combined = (image_logits + self.expression(g)) / 2
        return FusionOutput(torch.where(valid[:, None], combined, image_logits), v, g)
