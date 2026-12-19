from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pact_gbm.models.registry import build_model
from pact_gbm.training.engine import train_one_epoch


@pytest.mark.parametrize("paired", [True, False], ids=["paired", "unpaired"])
def test_active_transfer_changes_shared_update_in_training_engine(config, paired):
    """Exercise the actual optimizer path, separately for each transfer branch."""
    rng = np.random.default_rng(53)
    ids = [f"fixture-{i}" for i in range(4)]
    labels = np.array([0, 0, 1, 1])
    features = rng.normal(size=(4, 16, 512)).astype(np.float32)
    bank = SimpleNamespace(
        targets=rng.normal(size=(4, 50)).astype(np.float32),
        mask=np.ones((4, 50), dtype=bool),
        weights=np.ones(50, dtype=np.float32),
        confidence=np.full(4, 0.75, dtype=np.float32),
        paired=np.full(4, paired, dtype=bool),
        scores=rng.normal(size=(4, 50)).astype(np.float32),
        score_mask=np.ones((4, 50), dtype=bool),
    )
    states, probabilities, gradients = [], [], []
    for method, active in [("adapted_mm_moe", False), ("pact_gbm", False), ("pact_gbm", True)]:
        torch.manual_seed(17)
        model = build_model(config, method)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.training.lr,
            weight_decay=config.training.weight_decay,
        )
        current_bank = deepcopy(bank)
        if not active:
            current_bank.weights[:] = 0
        torch.manual_seed(29)
        stats = train_one_epoch(
            model,
            optimizer,
            config,
            17,
            0,
            ids,
            labels,
            features,
            ids,
            labels,
            current_bank,
            torch.device("cpu"),
        )
        component = "pair" if paired else "unpaired"
        other = "unpaired" if paired else "pair"
        assert stats[other] == 0
        assert (stats[component] > 0) == active
        coefficient = config.training.lambda_pair if paired else config.training.lambda_unpaired
        auxiliary = stats[component] * coefficient / config.training.auxiliary_ramp
        assert stats["loss"] == pytest.approx(
            sum(stats[k] for k in ["ce_mri", "ce_joint", "ce_gene"]) + auxiliary,
            abs=1e-6,
        )
        gradients.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
        states.append({n: p.detach().clone() for n, p in model.named_parameters()})
        model.eval()
        with torch.no_grad():
            probabilities.append(model.predict_mri(features=torch.tensor(features))["probabilities"])
    for name in states[0]:
        if not name.startswith("aux."):
            torch.testing.assert_close(states[0][name], states[1][name], atol=0, rtol=0)
        if name.startswith("mri.backbone."):
            torch.testing.assert_close(states[0][name], states[2][name], atol=0, rtol=0)
    for prefix in ["mri.projection.", "mri.attention.", "fusion.router_v.", "fusion.experts."]:
        # AdamW first-step rounding can yield equal weights despite distinct gradients.
        assert any(
            not torch.equal(gradients[1][n], gradients[2][n]) for n in gradients[1] if n.startswith(prefix)
        )
        assert all(
            torch.equal(gradients[0][n], gradients[1][n]) for n in gradients[0] if n.startswith(prefix)
        )
    assert any(
        not torch.equal(states[1][n], states[2][n]) for n in states[1] if n.startswith("mri.projection.")
    )
    torch.testing.assert_close(probabilities[0], probabilities[1], atol=0, rtol=0)
    assert not torch.equal(probabilities[1], probabilities[2])
