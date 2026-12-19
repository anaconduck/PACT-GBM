import torch

from pact_gbm.losses.auxiliary import auxiliary_loss
from pact_gbm.models.pact import PACTModel


def test_classification_mean_uses_valid_sample_count():
    from pact_gbm.losses.classification import classification_loss
    logits = torch.tensor([[2., -1.], [1., 0.], [-1., 1.]])
    labels = torch.tensor([0, 0, 1])
    weights = torch.tensor([.75, 1.5])
    expected = (torch.nn.functional.cross_entropy(logits, labels, reduction="none")*weights[labels]).mean()
    torch.testing.assert_close(classification_loss(logits, labels, weights), expected)


def test_masked_nan_and_detached_targets():
    q = torch.randn(3, 50, requires_grad=True)
    target = torch.randn(3, 50, requires_grad=True)
    weights = torch.ones(50, requires_grad=True)
    mask = torch.ones(3, 50, dtype=torch.bool)
    mask[0] = False
    target = target.masked_fill(~mask, float("nan"))
    target.retain_grad()
    loss = auxiliary_loss(q, target, mask, weights)
    loss.backward()
    assert torch.isfinite(q.grad).all()
    assert q.grad.abs().sum() > 0
    assert target.grad is None and weights.grad is None


def test_empty_aux_differentiable():
    q = torch.randn(0, 50, requires_grad=True)
    loss = auxiliary_loss(q, torch.zeros(0, 50), torch.zeros(0, 50, dtype=torch.bool), torch.zeros(50))
    assert loss.item() == 0
    loss.backward()
    assert q.grad is not None


def test_aux_reaches_mri_modules(config):
    model = PACTModel(config.model, None, synthetic=True)
    output = model.forward_train({"features": torch.randn(3, 16, 512)})
    loss = auxiliary_loss(output["aux"], torch.randn(3, 50), torch.ones(3, 50, dtype=torch.bool), torch.ones(50))
    loss.backward()
    for module in [model.mri.projection, model.mri.attention, model.fusion.router_v, model.fusion.experts, model.aux]:
        assert sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None) > 0
    assert all(p.grad is None for p in model.mri.backbone.parameters())


def test_disabled_pact_matches_baseline_update(config):
    torch.manual_seed(37)
    baseline = PACTModel(config.model, None, "adapted_mm_moe", synthetic=True)
    torch.manual_seed(37)
    pact = PACTModel(config.model, None, "pact_gbm", synthetic=True)
    x, labels = torch.randn(3, 16, 512), torch.tensor([0, 1, 0])
    results = []
    for model in [baseline, pact]:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
        torch.manual_seed(103)
        output = model.forward_train({"features": x})
        loss = torch.nn.functional.cross_entropy(output["logits"], labels)
        loss = loss+auxiliary_loss(output["aux"], torch.zeros(3, 50), torch.ones(3, 50, dtype=torch.bool), torch.zeros(50))
        loss.backward()
        results.append((output["logits"].detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None and not n.startswith("aux.")}))
        optimizer.step()
    torch.testing.assert_close(results[0][0], results[1][0], atol=0, rtol=0)
    for name in results[0][1]:
        torch.testing.assert_close(results[0][1][name], results[1][1][name], atol=0, rtol=0)
    for (name, a), (_, b) in zip(baseline.named_parameters(), pact.named_parameters()):
        if not name.startswith("aux."):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
