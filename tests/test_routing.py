import numpy as np
import torch
from pact_transfer.baselines import fit_baseline, predict
from pact_transfer.routing import coupling, routing_loss


def test_routing_block_support_and_gradients():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(50, 5))
    ids = list(map(str, range(50)))
    y = np.arange(50) % 2
    keys = ids[:48] + ["donor0", "donor1"]
    bank = keys, x[:, :3], y
    plan, m = coupling(x, y, ids, bank, 17, "pact_route", 0.75, 10000)
    assert m["active"] and np.isclose(plan.sum(), 0.75)
    assert not plan[:48].diagonal().any() and not plan[y[:, None] != y[None, :]].any()
    for cut in m["cuts"]:
        assert set(cut["held_out"]).isdisjoint(cut["transform_fit"] + cut["ridge_fit"])
    a = torch.randn(50, 2, requires_grad=True)
    b = torch.randn(50, 2, requires_grad=True)
    kl, _ = routing_loss(a.softmax(1), b.softmax(1), plan)
    kl.backward()
    assert a.grad.norm() > 0 and b.grad is None


def test_routing_fallback_and_export():
    x = np.random.default_rng(3).normal(size=(24, 4))
    ids = list(map(str, range(24)))
    y = np.arange(24) % 2

    def train(k, z):
        return fit_baseline(x, y, ids, bank=(ids, z, y), seed=17, variant=k, epochs=3)

    z = np.zeros((24, 3))
    ctrl, _ = train("moe", z)
    state, details = train("pact_route", z)
    assert not details["active"]
    assert not any("gene" in k or "router_g" in k or "rna" in k for k in state)
    np.testing.assert_allclose(predict("moe", x, ctrl), predict("pact_route", x, state), atol=1e-12)
    state, details = train("pact_route", x[:, :2])
    assert details["active"] and len(details["routing_history"]) == 3


def test_nested_weight_and_exclusion():
    from pact_transfer.blend import estimate, brier_weight

    x = np.random.default_rng(30).normal(size=(36, 4))
    ids = list(map(str, range(36)))
    y = np.arange(36) % 2
    bank = (ids[:30] + ["donor"], x[:31, :2], y[:31])
    fits = estimate(x, y, ids, bank, 17, 2, 0.75, 10000)
    for m in fits.values():
        assert m["status"] == "fitted"
        held = []
        for cut in m["cuts"]:
            assert not set(cut["held"]).intersection(cut["fit"] + cut["bank"])
            assert "donor" in cut["bank"]
            held.extend(cut["held"])
        assert sorted(held) == sorted(ids)
        a, b, w = m["kernel_oof"], m["expert_oof"], m["weight"]
        assert 0 <= w <= 1
        assert (
            np.mean((y - (1 - w) * a - w * b) ** 2)
            <= min(np.mean((y - a) ** 2), np.mean((y - b) ** 2)) + 1e-12
        )
    assert brier_weight(y, y, y) == 0.0
    assert brier_weight(y, 1 - y, y) == 1.0
    assert brier_weight(y, y, 1 - y) == 0.0


def test_hybrid_mri_replay(tmp_path):
    import pytest
    from pact_gbm.exceptions import DataError
    from pact_transfer.blend import combine
    from pact_transfer.model import fit_partition

    raw = np.random.default_rng(17).normal(size=(28, 5))
    x, unseen = raw[:24], raw[24:]
    ids = list(map(str, range(len(x))))
    y = np.arange(len(ids)) % 2
    bank = (ids, x[:, :3], y)
    paths = {}
    probs = {}
    for name in ("pact", "pact_route", "moe"):
        fit = fit_partition if name == "pact" else fit_baseline
        state, _ = fit(x, y, ids, variant=name, bank=bank, epochs=2, seed=17)
        paths[name] = tmp_path / (name + ".npz")
        np.savez(paths[name], **state)
        probs[name] = predict(name, unseen, state)
    for name, expert in (("pact_hybrid", "pact_route"), ("kernel_moe", "moe")):
        for weight in (0.0, 0.27, 1.0):
            model = combine(paths, expert, weight)
            assert not any("gene" in k or "rna" in k or "router_g" in k for k in model)
            np.testing.assert_allclose(
                predict(name, unseen, model),
                (1 - weight) * probs["pact"] + weight * probs[expert],
                atol=1e-12,
                rtol=0,
            )
            with pytest.raises(DataError):
                predict(name, unseen, model, rna=unseen)
