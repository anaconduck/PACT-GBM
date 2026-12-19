from types import SimpleNamespace
import numpy as np
import pytest
from external_data import multiview as mv
from pact_gbm.utils.io import read_json
from pact_gbm.exceptions import DataError


def test_internal_only_mixture(tmp_path):
    root = tmp_path / "outputs/smoke"
    ids = [f"TCGA-{i // 12:02d}-{i:04d}" for i in range(36)]
    genes = ["TCGA-00-0100", "TCGA-05-0101"]
    all_ids = ids + genes
    rng = np.random.default_rng(44)
    x = rng.normal(size=(38, 1997))
    features = dict(zip(ids, x[:36], strict=True))
    study = SimpleNamespace(
        plan=dict(ids=ids, genes=genes),
        rna=set(all_ids),
        records={k: dict(is_external=False) for k in all_ids},
        cfg=SimpleNamespace(experiments=SimpleNamespace(transport_mass=0.75, max_edges=10000)),
        raw=lambda keys: (x[[all_ids.index(k) for k in keys], :4], np.ones((len(keys), 4), bool)),
        y=lambda keys: np.array([all_ids.index(k) % 2 for k in keys]),
    )
    metrics, models = mv.train(study, features, [17], root)
    assert metrics["multiview"]["n"] == len(ids)
    for cut in read_json(root / "held_site.json")["cuts"]:
        blocked = set(map(mv.robust.site, cut["held"]))
        assert sorted(k for c in cut["inner"] for k in c["held"]) == sorted(cut["fit"])
        for c in [cut, *cut["inner"]]:
            assert blocked.isdisjoint(map(mv.robust.site, c["fit"] + c["bank"]))
            assert set(c["held"]).isdisjoint(c["fit"] + c["bank"])
            assert set(map(mv.robust.site, c["held"])).isdisjoint(map(mv.robust.site, c["fit"] + c["bank"]))
    pred = mv.ensemble(root, models, x)
    np.testing.assert_allclose(pred[:1], mv.ensemble(root, models, x[:1]))
    assert np.isfinite(pred).all() and pred.shape == (38, 2)
    with np.load(root / "model_17.npz", allow_pickle=False) as state:
        assert (state["theta"][1:] >= 0).all()
        assert all("rna" not in k and "label" not in k for k in state)
        np.testing.assert_allclose(pred, mv.predict(x, state))
    (root / "model_17.npz").write_bytes(b"modified")
    with pytest.raises(DataError, match="Changed MRI"):
        mv.ensemble(root, models, x)


def test_calibration():
    y = np.arange(60) % 2
    scores = np.zeros((60, len(mv.VIEWS)))
    scores[:, 2] = 2 * y - 1
    scores[:, 3] = -scores[:, 2]
    coef = mv.calibrate(scores, y)
    assert coef[3] > 0 and coef[4] == 0
    with pytest.raises(DataError):
        mv.calibrate(scores, np.zeros_like(y))


def test_mixed_site_weights_and_offset_invariance():
    y = np.array([0, 1, 0, 0, 1, 1, 1])
    groups = np.array([0, 0, 1, 1, 1, 1, 2])
    x = np.arange(42).reshape(7, 6)
    d, w = mv.site_contrasts(x, y, groups)
    assert len(w) == 5 and w[0] == pytest.approx(w[1:].sum())
    assert w.sum() == pytest.approx(len(y))
    shifted, _ = mv.site_contrasts(x + 100 * groups[:, None], y, groups)
    np.testing.assert_array_equal(d, shifted)
    assert np.isfinite(mv.calibrate(x, y, groups)).all()
