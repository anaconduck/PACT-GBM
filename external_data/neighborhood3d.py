"""Local center/surround contrasts in paired MRI sequences on the 2 mm grid."""

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import read_json, save_npz, write_json

if __package__:
    from . import volume
else:
    import volume

SCALES = (3, 5, 9)
# Three response maps, each with five spatial statistics and eleven co-located attributes.
BLOCKS = (0, 48, 96, 144)
VERSION = object_hash([volume.VERSION, file_hash(Path(__file__))])


def normalized(images):
    if images.ndim != 4 or len(images) != 4 or not np.isfinite(images).all():
        raise DataError("Expected four finite MRI volumes")
    support = ndi.binary_erosion((images != 0).all(0), iterations=2)
    if support.sum() < 1000:
        raise DataError("Insufficient 3D support")
    # Crop symmetrically about the midpoint of the brain extent on the RAS left-right axis.
    axes = np.where(support)
    crop = tuple(slice(a.min(), a.max() + 1) for a in axes)
    mask = support[crop]
    valid = mask & mask[::-1]
    if valid.sum() < 1000:
        raise DataError("Insufficient bilateral support")
    channels = []
    for image in images:
        a = image[crop].astype(np.float32)
        lo, mid, hi = np.percentile(a[valid], [25, 50, 75])
        if hi <= lo:
            raise DataError("Constant channel in 3D neighborhood")
        channels.append(np.clip((a - mid) * 1.349 / (hi - lo), -6, 9).astype(np.float32))
    return np.stack(channels), valid


def summarize(score, valid, attributes):
    values = score[valid]
    k = max(1, int(np.ceil(0.005 * len(values))))
    cutoff = np.partition(values, -k)[-k]
    chosen = valid & (score >= cutoff) & (score > 0)
    peak = np.where(chosen, score, 0.0)
    mass = peak.sum(dtype=np.float64)
    if mass <= 0:
        return np.zeros(16)
    # Continuous peak strength plus extent and connectivity at half the peak.
    region = valid & (score >= 0.5 * values.max())
    labels, n = ndi.label(region, structure=ndi.generate_binary_structure(3, 2))
    biggest = np.bincount(labels[region], minlength=n + 1)[1:].max()
    stats = [
        values.max(),
        np.mean(np.maximum(values, 0)),
        np.sum(peak * peak, dtype=np.float64) / mass,
        region.sum() / len(values),
        biggest / len(values),
    ]
    weights = peak[chosen].astype(np.float64) / mass
    return np.r_[stats, [np.sum(a[chosen] * weights) for a in attributes]]


def descriptor(images):
    channels, mask = normalized(images)
    fields = np.concatenate([mask[None].astype(np.float32), channels * mask])
    rows = []
    for side in SCALES:
        outer = 2 * side + 1
        core = ndi.uniform_filter(fields, size=(1, side, side, side), mode="constant")
        shell = ndi.uniform_filter(fields, size=(1, outer, outer, outer), mode="constant")
        ratio = (side / outer) ** 3
        shell = (shell - ratio * core) / (1 - ratio)
        valid = mask & (core[0] > 0.9) & (shell[0] > 0.75)
        if not valid.any():
            raise DataError("No sufficiently supported 3D neighborhoods")
        t1, post, t2, flair = core[1:] / core[0].clip(min=0.01)
        s1, sp, s2, sf = shell[1:] / shell[0].clip(min=0.01)
        change = post - t1
        surrounding = sp - s1
        fluid = np.minimum(t2, flair)
        asym = change - change[::-1]
        local = change - surrounding
        outer_fluid = np.minimum(s2, sf)
        # Responses are image statistics, not delineated tissue types.
        focus = np.minimum.reduce([post, change, asym]) * np.maximum(outer_fluid, 0)
        ring = np.minimum.reduce([surrounding, sp, -local, t2])
        diffuse = np.minimum(fluid, fluid - fluid[::-1])
        attributes = (
            post,
            t1,
            t2,
            flair,
            change,
            asym,
            local,
            sp,
            surrounding,
            outer_fluid,
            fluid - outer_fluid,
        )
        for score in (focus, ring, diffuse):
            rows.append(summarize(score, valid, attributes))
    result = np.concatenate(rows)
    if result.shape != (BLOCKS[-1],) or not np.isfinite(result).all():
        raise DataError("Invalid 3D neighborhoods")
    return result


def cached(cache, paths, expected):
    hashes = {k: file_hash(paths[k]) for k in volume.SEQUENCES}
    if hashes != expected:
        raise DataError("Changed MRI source for neighborhood features")
    path = cache / (object_hash([VERSION, hashes]) + ".npz")
    meta = path.with_suffix(".json")
    if meta.exists():
        if read_json(meta)["hash"] != file_hash(path):
            raise DataError("Changed neighborhood cache")
        with np.load(path, allow_pickle=False) as data:
            values = data["values"]
        if values.shape != (BLOCKS[-1],) or not np.isfinite(values).all():
            raise DataError("Invalid cached neighborhoods")
        return values
    values = descriptor(volume.load(paths))
    save_npz(path, values=values)
    write_json(meta, dict(hash=file_hash(path), version=VERSION))
    return values


def extract(cfg, records, root=None, hashes=None):
    rows = []
    for i, record in enumerate(records, 1):
        if root is None:
            paths = volume.internal_paths(cfg, record)
            expected = record["volume_hashes"]
        else:
            paths = {k: root / v for k, v in record["sequences"].items()}
            expected = {k: hashes[v] for k, v in record["sequences"].items()}
        rows.append(cached(cfg.path("artifacts/neighborhood3d"), paths, expected))
        if i % 10 == 0 or i == len(records):
            print(f"3D neighborhoods {i}/{len(records)}", flush=True)
    return np.stack(rows)
