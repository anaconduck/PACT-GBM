from pathlib import Path

import torch
from torch import nn

from pact_gbm.config import ModelConfig
from pact_gbm.exceptions import DataError
from pact_gbm.models.fusion_baselines import AdaptedMMMoE, LogitFusion
from pact_gbm.models.mri_encoder import MRIEncoder
from pact_gbm.models.spatial import SPATIAL_SETS, SpatialEncoder
from pact_gbm.models.pathway_encoder import PathwayEncoder


class PACTModel(nn.Module):
    def __init__(
        self, config: ModelConfig, weights: Path | None, method: str = "pact_gbm", synthetic: bool = False
    ):
        super().__init__()
        self.method = method
        encoder = SpatialEncoder if config.feature_set in SPATIAL_SETS else MRIEncoder
        self.mri = encoder(config, weights, synthetic)
        self.gene = PathwayEncoder(config.dropout)
        kind = {"adapted_mm_ef": "ef", "adapted_mm_lf": "lf"}.get(method, "moe")
        self.fusion = (
            LogitFusion(method)
            if method in {"late_logits", "dense_attention"}
            else AdaptedMMMoE(config.dropout, kind)
        )
        # Auxiliary and comparator-only heads never perturb the shared RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.aux = nn.Linear(12, 50)
            self.unimodal = nn.Sequential(
                nn.Linear(12, 12), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(12, 2)
            )
        if method in {"mri_only", "label_smoothing", "generic_paired_kd", "gene_only"}:
            self.fusion.requires_grad_(False)
            self.aux.requires_grad_(False)
            if method == "gene_only":
                self.mri.requires_grad_(False)
            else:
                self.gene.requires_grad_(False)
        else:
            self.unimodal.requires_grad_(False)
            if method in {
                "late_logits",
                "dense_attention",
                "adapted_mm_moe",
                "adapted_mm_ef",
                "adapted_mm_lf",
                "label_smoothing",
            }:
                self.aux.requires_grad_(False)

    def forward_train(self, batch: dict, targets: dict | None = None) -> dict:
        v = self.mri.encode_cached(batch["features"]).v if "features" in batch else None
        g = self.gene(batch["scores"], batch["mask"]) if "scores" in batch else None
        if self.method in {"mri_only", "label_smoothing", "generic_paired_kd"}:
            if v is None:
                raise DataError("MRI-only student requires MRI")
            return {"logits": self.unimodal(v), "aux": self.aux(v)}
        if self.method == "gene_only":
            if g is None:
                raise DataError("Gene-only model requires observed RNA")
            return {"logits": self.unimodal(g)}
        if isinstance(self.fusion, LogitFusion):
            output = self.fusion(v, g, batch)
        else:
            output = self.fusion(v, g, batch.get("modality_mask"))
        return {"logits": output.logits, "aux": self.aux(output.zv), "fusion": output}

    def predict_mri(self, images: torch.Tensor | None = None, features: torch.Tensor | None = None) -> dict:
        if (images is None) == (features is None):
            raise DataError("Provide exactly one of images or features")
        if self.method == "gene_only":
            raise DataError("gene_only has no MRI-only prediction interface")
        if images is not None:
            features = self.mri.encode_images(images).to(next(self.mri.projection.parameters()).device)
        v = self.mri.encode_cached(features).v
        logits = (
            self.unimodal(v)
            if self.method in {"mri_only", "label_smoothing", "generic_paired_kd"}
            else self.fusion(v=v).logits
        )
        return {"logits": logits, "probabilities": torch.softmax(logits.float(), dim=1)}


class MRIExport(nn.Module):
    """Deployment object contains only MRI encoder, MRI router/experts, and classifier."""

    def __init__(self, model: PACTModel):
        import copy

        super().__init__()
        self.mri = copy.deepcopy(model.mri)
        self.method = model.method
        self.kind = model.fusion.kind
        if model.method in {"mri_only", "label_smoothing", "generic_paired_kd"}:
            self.classifier = copy.deepcopy(model.unimodal)
        elif isinstance(model.fusion, LogitFusion):
            self.classifier = copy.deepcopy(model.fusion.image)
        else:
            self.classifier = copy.deepcopy(model.fusion.classifier)
            if self.kind == "moe":
                self.experts = copy.deepcopy(model.fusion.experts)
                self.router = copy.deepcopy(model.fusion.router_v)
            elif self.kind == "lf":
                self.transform = copy.deepcopy(model.fusion.transform_v)

    def predict_mri(self, images: torch.Tensor | None = None, features: torch.Tensor | None = None) -> dict:
        if (images is None) == (features is None):
            raise DataError("Provide exactly one of images or features")
        if images is not None:
            features = self.mri.encode_images(images).to(next(self.mri.projection.parameters()).device)
        v = self.mri.encode_cached(features).v
        if self.method in {
            "mri_only",
            "label_smoothing",
            "generic_paired_kd",
            "dense_attention",
            "late_logits",
        }:
            logits = self.classifier(v)
        else:
            if self.kind == "moe":
                weights = torch.softmax(self.router(v).float(), dim=1)
                v = v + (weights.unsqueeze(-1) * torch.stack([e(v) for e in self.experts], dim=1)).sum(1)
            elif self.kind == "lf":
                v = self.transform(v)
            logits = self.classifier(
                torch.cat([v, torch.zeros_like(v), v.new_tensor([1, 0]).expand(len(v), 2)], dim=1)
            )
        return {"logits": logits, "probabilities": logits.float().softmax(1)}
