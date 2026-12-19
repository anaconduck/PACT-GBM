from types import SimpleNamespace
import numpy as np
import pytest
from external_data import robust
from pact_gbm.exceptions import DataError
from pact_gbm.utils.io import read_json


def test_geometry_downweights_site_and_predictions_are_individual():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(60, 8))
    groups = np.repeat(np.arange(3), 20)
    y = np.arange(60) % 2
    x[:, 0] = groups
    state = robust.fit(x, y, groups, dict(active=False, sample_weight=np.ones(60)), (0, 4, 8))
    assert state["weight"][0] < state["weight"][1]
    assert np.linalg.eigvalsh(robust.similarity(state["support"], state["support"])).min() > -1e-8
    np.testing.assert_allclose(robust.predict(x[:1], state), robust.predict(x, state)[:1])
    with pytest.raises(DataError):
        robust.predict(x[:, :3], state)


def test_held_site_excludes_donors_and_exports(tmp_path):
    root = tmp_path / "outputs/smoke"
    rng = np.random.default_rng(23)
    ids = [f"TCGA-{i // 10:02d}-{i:04d}" for i in range(30)]
    donors = ["TCGA-00-0090", "TCGA-03-0091"]
    all_ids = ids + donors
    x = rng.normal(size=(32, 1997))
    features = dict(zip(ids, x[:30], strict=True))
    study = SimpleNamespace(
        plan=dict(ids=ids, genes=donors),
        rna=set(all_ids),
        cfg=SimpleNamespace(experiments=SimpleNamespace(transport_mass=0.75, max_edges=10000)),
        records={i: dict(is_external=False) for i in all_ids},
        raw=lambda keys: (x[[all_ids.index(k) for k in keys], :2], np.ones((len(keys), 2), bool)),
        y=lambda keys: np.array([all_ids.index(k) % 2 for k in keys]),
    )
    metrics, models = robust.develop(study, features, root, [17])
    assert metrics["n"] == 30 and len(models) == 1
    for cut in read_json(root / "held_site.json")["cuts"]:
        assert set(map(robust.site, cut["held"])).isdisjoint(map(robust.site, cut["bank"] + cut["fit"]))
    with np.load(root / "kernel_17.npz", allow_pickle=False) as state:
        assert np.isfinite(robust.predict(x, state)).all()
