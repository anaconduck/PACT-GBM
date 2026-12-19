import pytest
import torch

from pact_gbm.exceptions import DataError
from pact_gbm.models.fusion_baselines import AdaptedMMMoE
from pact_gbm.models.pact import PACTModel


def test_shapes_attention_router_and_frozen_bn(config):
    model = PACTModel(config.model, None, synthetic=True)
    before = model.mri.backbone.bn1.running_mean.clone()
    model.train()
    assert not model.mri.backbone.training
    assert not any(p.requires_grad for p in model.mri.backbone.parameters())
    features = torch.randn(3, 16, 512)
    representation = model.mri.encode_cached(features)
    assert representation.pooled.shape == (3, 512)
    assert representation.v.shape == (3, 12)
    torch.testing.assert_close(representation.slice_attention.sum(1), torch.ones(3))
    gene = model.gene(torch.randn(3, 50), torch.ones(3, 50, dtype=torch.bool))
    output = model.fusion(representation.v, gene)
    assert output.logits.shape == (3, 2)
    torch.testing.assert_close(output.router_v.sum(1), torch.ones(3))
    torch.testing.assert_close(output.router_g.sum(1), torch.ones(3))
    torch.testing.assert_close(before, model.mri.backbone.bn1.running_mean)
    with pytest.raises(DataError):
        model.fusion()


@pytest.mark.parametrize("kind", ["moe", "ef", "lf"])
def test_absent_representation_zero(kind):
    model = AdaptedMMMoE(kind=kind)
    out = model(v=torch.randn(2, 12))
    assert torch.count_nonzero(out.zg) == 0


def test_research_missing_weights(config):
    with pytest.raises(DataError, match="checkpoint"):
        PACTModel(config.model, None, synthetic=False)


def test_all_registered_models_forward_backward(config):
    from pact_gbm.models.registry import METHODS, build_model

    for method in METHODS:
        model = build_model(config, method)
        batch = {
            "features": torch.randn(2, 16, 512),
            "scores": torch.randn(2, 50),
            "mask": torch.ones(2, 50, dtype=torch.bool),
        }
        output = model.forward_train(batch)
        loss = torch.nn.functional.cross_entropy(output["logits"], torch.tensor([0, 1]))
        loss.backward()
        assert torch.isfinite(loss)
        assert any(
            p.grad is not None and torch.any(p.grad != 0) for p in model.parameters() if p.requires_grad
        )
