"""Patient-local 3D contrast descriptors. No labels, learned transforms or tumor masks."""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from pact_gbm.data.archive_utils import safe_name
from pact_gbm.data.mri_preprocessing import SEQUENCES
from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import read_json, write_json, save_npz

VERSION = file_hash(Path(__file__))
WIDTH = 96


def internal_paths(cfg, record):
    paths = {}
    for key in SEQUENCES:
        ref = record["sequences"][key]
        if "::" in ref:
            _, member = ref.split("::", 1)
            safe_name(member)
            root = cfg.derived / "extracted" / record["source_hashes"][key]
            path = root / member
            if not path.resolve().is_relative_to(root.resolve()):
                raise DataError("Invalid extracted path")
        else:
            path = Path(ref)
        paths[key] = path
    return paths


def load(paths):
    # All structural inputs in this protocol are already coregistered 1 mm volumes.
    # Two-voxel block averaging uses every plane, including the final odd plane.
    fields = []
    for key in SEQUENCES:
        img = nib.as_closest_canonical(nib.load(paths[key]))
        if (
            len(img.shape) != 3
            or not np.allclose(img.affine[:3, :3], np.eye(3), atol=1e-4)
            or not np.isfinite(img.affine).all()
        ):
            raise DataError("Expected an axis-aligned 1 mm RAS volume")
        if not fields:
            shape, affine = img.shape, img.affine
        elif img.shape != shape or not np.allclose(img.affine, affine, atol=1e-4):
            raise DataError("Mismatched structural MRI grids")
        image = img.get_fdata(dtype=np.float32, caching="unchanged")
        if not np.isfinite(image).all():
            raise DataError("Nonfinite structural MRI")
        image = np.pad(image, [(0, n % 2) for n in shape], mode="edge")
        a, b, c = (n // 2 for n in image.shape)
        fields.append(image.reshape(a, 2, b, 2, c, 2).mean((1, 3, 5)))
    return np.stack(fields)


def connected(mask):
    labels, n = ndi.label(mask, structure=ndi.generate_binary_structure(3, 2))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sizes[0] = 0
    largest = int(sizes.argmax())
    return sizes[labels] >= 16, (labels == largest) & (sizes[largest] >= 16)


def descriptor(images):
    if images.ndim != 4 or len(images) != 4 or not np.isfinite(images).all():
        raise DataError("Expected four finite channels")
    brain = ndi.binary_erosion((images != 0).all(axis=0), iterations=2)
    if brain.sum() < 1000:
        raise DataError("Too little common brain support")
    # Estimate the reflection axis from the brain, independently of crop padding.
    left = np.flatnonzero(brain.any((1, 2)))
    region = slice(left[0], left[-1] + 1)
    brain = brain[region]
    valid = brain & brain[::-1]
    count = int(valid.sum())
    if count < 1000:
        raise DataError("Too little bilateral support")
    normalized = []
    for image in images[:, region]:
        lo, med, hi = np.percentile(image[valid], [25, 50, 75])
        if hi <= lo:
            raise DataError("Degenerate MRI intensity distribution")
        z = np.clip((image - med) * 1.349 / (hi - lo), -6, 9)
        normalized.append(ndi.gaussian_filter(z, 0.8))
    t1, post, t2, flair = normalized
    change = post - t1
    bright = np.minimum(post, change)
    fluid = np.minimum(t2, flair)
    asym = change - change[::-1]
    excess = flair - flair[::-1]
    high = np.minimum(bright, asym)
    surround = ndi.maximum_filter(fluid, size=7)
    joint = np.minimum(high, surround)
    # Patch averages suppress narrow peaks. Multi-scale contrasts retain local rims.
    bg = ndi.uniform_filter(change, size=9)
    rim = np.minimum(bg - change, t2)
    abnormal, _ = connected(valid & (fluid > 1) & (excess > 0.6))
    near = ndi.maximum_filter(abnormal, size=7)
    stats = []
    for response in (post, change, bright, high, fluid, excess, joint, rim):
        pooled = ndi.uniform_filter(response, size=3)
        stats.extend(np.percentile(pooled[valid], [95, 99, 99.9, 99.99]))
    for score in (bright, high, fluid, joint):
        for threshold in (1.0, 2.0):
            kept, main = connected(valid & (score > threshold))
            denom = max(1, int(kept.sum()))
            stats.extend(
                [
                    kept.sum() / count,
                    main.sum() / count,
                    main.sum() / denom,
                    (kept & near).sum() / count,
                    (kept & abnormal).sum() / denom,
                    np.sum(change, where=kept) / denom,
                    np.sum(flair, where=kept) / denom,
                    (ndi.binary_erosion(main).sum() / max(1, int(main.sum()))),
                ]
            )
    result = np.asarray(stats, dtype=float)
    if result.shape != (WIDTH,) or not np.isfinite(result).all():
        raise DataError("Invalid volume features")
    return result


def cached(cache, paths, expected):
    hashes = {k: file_hash(paths[k]) for k in SEQUENCES}
    if hashes != expected:
        raise DataError("Volume checksum changed")
    dest = cache / (object_hash([VERSION, hashes]) + ".npz")
    meta = dest.with_suffix(".json")
    if meta.exists():
        if read_json(meta)["sha256"] != file_hash(dest):
            raise DataError("Invalid 3D cache checksum")
        with np.load(dest, allow_pickle=False) as data:
            vector = data["values"]
        if vector.shape != (WIDTH,) or not np.isfinite(vector).all():
            raise DataError("Invalid cached 3D features")
        return vector
    vector = descriptor(load(paths))
    save_npz(dest, values=vector)
    write_json(meta, dict(sha256=file_hash(dest), version=VERSION))
    return vector


def extract(cfg, records, root=None, hashes=None):
    rows = []
    for n, r in enumerate(records, 1):
        if root is None:
            paths = internal_paths(cfg, r)
            expected = r["volume_hashes"]
        else:
            paths = {k: root / v for k, v in r["sequences"].items()}
            expected = {k: hashes[v] for k, v in r["sequences"].items()}
        rows.append(cached(cfg.path("artifacts/volume3d"), paths, expected))
        if n % 10 == 0 or n == len(records):
            print(f"3D MRI {n}/{len(records)}", flush=True)
    return np.stack(rows)
