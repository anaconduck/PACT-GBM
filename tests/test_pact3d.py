from types import SimpleNamespace
import nibabel as nib
import numpy as np
import pytest

from external_data import pact3d as p, volume
from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import read_json


def test_grid_cache_and_full_extent(tmp_path):
    root = tmp_path / "outputs/smoke"
    root.mkdir(parents=True)
    rng = np.random.default_rng(1)
    paths = {}
    for k in volume.SEQUENCES:
        x = rng.normal(50, 5, (36, 38, 35)).astype(np.float32)
        paths[k] = root / (k + ".nii.gz")
        nib.save(nib.Nifti1Image(x, np.eye(4)), paths[k])
    img = volume.load(paths)
    assert img.shape == (4, 18, 19, 18)
    np.testing.assert_allclose(img[-1, 0, 0, -1], x[:2, :2, -1].mean(), rtol=1e-6)
    sha = {k: file_hash(v) for k, v in paths.items()}
    vec = volume.cached(root, paths, sha)
    assert vec.shape == (96,) and np.isfinite(vec).all()
    np.testing.assert_array_equal(vec, volume.cached(root, paths, sha))
    with pytest.raises(DataError, match="checksum"):
        volume.cached(root, paths, {})
    affine = np.eye(4)
    affine[0, 3] = 10
    nib.save(nib.Nifti1Image(x, affine), paths["t1ce"])
    with pytest.raises(DataError, match="grid"):
        volume.load(paths)


def test_3d_contrast_and_components():
    rng = np.random.default_rng(7)
    x = rng.normal(25, 3, (4, 30, 32, 34))
    before = volume.descriptor(x)
    x[1, 5:14, 10:19, 8:15] += 22
    assert not np.allclose(before, volume.descriptor(x))
    np.testing.assert_allclose(volume.descriptor(x), volume.descriptor(3 * x), atol=1e-8)
    mask = np.zeros((10, 10, 10), dtype=bool)
    mask[:3, :3, :3] = True
    mask[-1, -1, -1] = True
    kept, main = volume.connected(mask)
    assert kept.sum() == main.sum() == 27


@pytest.mark.parametrize("local", [False, True])
def test_train_and_predict_3d(tmp_path, local):
    root = tmp_path / "outputs/smoke"
    ids = [f"TCGA-{i // 12:02d}-{i:04d}" for i in range(36)]
    genes = ["TCGA-00-0100", "TCGA-05-0101"]
    all_ids = ids + genes
    rng = np.random.default_rng(44)
    x = rng.normal(size=(38, 1997 + 96))
    orig = x
    if local:
        x = np.column_stack([x, rng.normal(size=(38, 144))])
    features = dict(zip(ids, x[:36], strict=True))
    study = SimpleNamespace(
        plan=dict(ids=ids, genes=genes),
        rna=set(all_ids),
        records={k: dict(is_external=False) for k in all_ids},
        cfg=SimpleNamespace(experiments=SimpleNamespace(transport_mass=0.75, max_edges=10000)),
        raw=lambda keys: (x[[all_ids.index(k) for k in keys], :4], np.ones((len(keys), 4), bool)),
        y=lambda keys: np.array([all_ids.index(k) % 2 for k in keys]),
    )
    metrics, models = p.train(study, features, [17], root)
    assert set(metrics) == set(p.LOCAL_METHODS if local else p.METHODS)
    for cut in read_json(root / "held_site.json")["cuts"]:
        blocked = set(map(p.robust.site, cut["held"]))
        assert blocked.isdisjoint(map(p.robust.site, cut["fit"] + cut["bank"]))
    scores = p.replay(root, models, x)
    np.testing.assert_allclose(scores[:1], p.replay(root, models, x[:1]))
    np.testing.assert_allclose(scores[:, 3], scores[:, :2].mean(1))
    if local:
        np.testing.assert_allclose(scores[:, -1], scores[:, [0, 1, 4]].mean(1))
        prior, _ = p.fit(study, dict(zip(ids, orig[:36], strict=True)), ids, [], 17)
        np.testing.assert_allclose(p.predict(orig, prior), scores[:, :4], rtol=0, atol=1e-11)
        with pytest.raises(DataError):
            p.predict(x, prior)
    with np.load(root / "model_17.npz", allow_pickle=False) as state:
        assert all("rna" not in k and "label" not in k for k in state)
    (root / "model_17.npz").write_bytes(b"invalid")
    with pytest.raises(DataError, match="checksum"):
        p.replay(root, models, x)


def test_local_response_reflection_scaling_and_cache(tmp_path):
    from external_data import neighborhood3d as local

    rng = np.random.default_rng(11)
    images = rng.normal(50, 3, (4, 34, 34, 34)).astype(np.float32)
    baseline = local.descriptor(images)
    images[1, 6:13, 13:20, 12:19] += 16
    images[2:, 5:15, 11:22, 11:22] += 8
    v = local.descriptor(images)
    assert v.shape == (144,) and np.isfinite(v).all()
    assert not np.allclose(baseline, v)
    np.testing.assert_allclose(local.descriptor(images[:, ::-1]), v, atol=2e-5)
    np.testing.assert_allclose(local.descriptor(images * 2), v, atol=2e-5)
    root = tmp_path / "outputs/smoke"
    root.mkdir(parents=True)
    paths = {}
    with pytest.raises(DataError, match="supported"):
        local.descriptor(images[:, :17, :17, :17])
    for k, im in zip(volume.SEQUENCES, images, strict=True):
        paths[k] = root / (k + ".nii.gz")
        nib.save(nib.Nifti1Image(np.kron(im, np.ones((2, 2, 2), dtype=np.float32)), np.eye(4)), paths[k])
    hashes = {k: file_hash(v) for k, v in paths.items()}
    first = local.cached(root, paths, hashes)
    np.testing.assert_array_equal(local.cached(root, paths, hashes), first)
    next(root.glob("*.npz")).write_bytes(b"bad")
    with pytest.raises(DataError, match="cache"):
        local.cached(root, paths, hashes)
