import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as functional
from nibabel.processing import resample_from_to


from pact_gbm.config import PreprocessingConfig
from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import save_npz, write_json
from pact_gbm.utils.reproducibility import artifact_provenance

SEQUENCES = ("t1", "t1ce", "t2", "flair")


def rigid_register(moving: nib.Nifti1Image, reference: nib.Nifti1Image) -> nib.Nifti1Image:
    try:
        import SimpleITK as sitk
    except ImportError as error:
        raise DataError(
            "registration_required: install optional SimpleITK for rigid within-patient registration"
        ) from error

    def to_sitk(image: nib.Nifti1Image):
        obj = sitk.GetImageFromArray(image.get_fdata(dtype=np.float32).transpose(2, 1, 0))
        ras_to_lps = np.diag([-1.0, -1.0, 1.0])
        affine = image.affine
        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        obj.SetSpacing(tuple(spacing))
        obj.SetDirection(tuple((ras_to_lps @ affine[:3, :3] / spacing).ravel()))
        obj.SetOrigin(tuple(ras_to_lps @ affine[:3, 3]))
        return obj

    fixed, move = to_sitk(reference), to_sitk(moving)
    initial = sitk.CenteredTransformInitializer(
        fixed, move, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(32)
    method.SetMetricSamplingStrategy(method.REGULAR)
    method.SetMetricSamplingPercentage(0.2, seed=17)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 0.001, 200)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(initial)
    transform = method.Execute(fixed, move)
    if not np.isfinite(method.GetMetricValue()):
        raise DataError("Rigid registration failed its finite-metric QC")
    registered = sitk.Resample(move, fixed, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return nib.Nifti1Image(sitk.GetArrayFromImage(registered).transpose(2, 1, 0), reference.affine)


def convert_dicom(series_dir: Path, output: Path) -> list[Path]:
    exe = shutil.which("dcm2niix")
    if not exe:
        raise DataError(
            "DICOM conversion requires local dcm2niix and an explicitly selected series directory"
        )
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [exe, "-z", "y", "-b", "y", "-ba", "y", "-f", "%s_%p", "-o", str(output), str(series_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    result = sorted(output.glob("*.nii.gz"))
    if not result:
        raise DataError("dcm2niix produced no volumes; verify the selected DICOM series")
    return result


def preprocess(
    paths: dict[str, Path],
    config: PreprocessingConfig,
    output: Path,
    brain_mask: Path | None = None,
    segmentation: Path | None = None,
) -> dict:
    if set(paths) != set(SEQUENCES):
        raise DataError(f"MRI requires ordered sequences {SEQUENCES}")
    images = {}
    original = {}
    for seq in SEQUENCES:
        image = nib.load(paths[seq])
        if (
            len(image.shape) != 3
            or not np.isfinite(image.affine).all()
            or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8
        ):
            raise DataError(f"Invalid 3D image or affine: {seq}")
        if any(z <= 0 or not np.isfinite(z) for z in image.header.get_zooms()):
            raise DataError(f"Invalid voxel spacing: {seq}")
        if not np.isfinite(np.asanyarray(image.dataobj)).all():
            raise DataError(f"Nonfinite MRI voxels: {seq}")
        original[seq] = {
            "affine": image.affine.tolist(),
            "shape": list(image.shape),
            "orientation": list(nib.aff2axcodes(image.affine)),
        }
        images[seq] = nib.as_closest_canonical(image)
    ref = images["t1"]
    if not config.coregistered and not config.registration:
        raise DataError("registration_required: affine resampling does not establish anatomical alignment")
    arrays = []
    for seq in SEQUENCES:
        image = images[seq]
        if config.registration and seq != "t1":
            image = rigid_register(image, ref)
        if image.shape != ref.shape or not np.allclose(image.affine, ref.affine, atol=1e-4):
            # Reject disjoint physical fields before interpolation.
            corners = np.array(
                [
                    [x, y, z]
                    for x in [0, image.shape[0] - 1]
                    for y in [0, image.shape[1] - 1]
                    for z in [0, image.shape[2] - 1]
                ]
            )
            world = nib.affines.apply_affine(image.affine, corners)
            vox = nib.affines.apply_affine(np.linalg.inv(ref.affine), world)
            if np.any(vox.max(axis=0) < 0) or np.any(vox.min(axis=0) >= np.array(ref.shape)):
                raise DataError("No overlapping physical field of view")
            image = resample_from_to(image, ref, order=1)
        values = image.get_fdata(dtype=np.float32)
        if not np.isfinite(values).all():
            raise DataError(f"Nonfinite MRI voxels: {seq}")
        arrays.append(values)
    if brain_mask:
        support = resample_from_to(nib.load(brain_mask), ref, order=0).get_fdata() > 0
    elif config.skull_stripped:
        support = arrays[0] != 0
    else:
        raise DataError("Non-skull-stripped MRI requires a valid local brain mask")
    fraction = float(support.mean())
    if not config.support_min_fraction <= fraction <= config.support_max_fraction:
        raise DataError(f"Brain support outside QC limits: fraction={fraction}")
    coords = np.argwhere(support)
    spacing = np.linalg.norm(ref.affine[:3, :3], axis=0)
    margin = np.ceil(config.margin_mm / spacing).astype(int)
    margin[2] = 0
    low, high = np.maximum(coords.min(0) - margin, 0), np.minimum(coords.max(0) + margin + 1, ref.shape)
    z_positions = np.rint(np.linspace(low[2], high[2] - 1, config.slices)).astype(int)
    crop = np.s_[low[0] : high[0], low[1] : high[1]]
    sampled = np.stack([a[crop][:, :, z_positions].transpose(2, 0, 1) for a in arrays], axis=1)
    foreground = sampled != 0
    count = foreground.sum((2, 3), keepdims=True).clip(min=1)
    mean = sampled.sum((2, 3), keepdims=True, dtype=np.float64) / count
    centered = np.where(foreground, sampled - mean, 0.0)
    sd = np.sqrt((centered**2).sum((2, 3), keepdims=True) / count)
    normalized = np.divide(centered, sd, out=np.zeros_like(centered), where=sd > 1e-8)
    if not np.any(normalized, axis=(0, 2, 3)).all():
        raise DataError("Empty or constant sequence after slice selection")
    resized = (config.size, config.size)
    padding = [0] * 4
    tensor = functional.interpolate(
        torch.tensor(normalized, dtype=torch.float32), size=resized, mode="bilinear", align_corners=False
    )
    if not torch.isfinite(tensor).all():
        raise DataError("Nonfinite prepared tensor")
    values = tensor.numpy()
    stored = values.astype(config.storage_dtype)
    if not np.allclose(values, stored.astype(np.float32), atol=0.005, rtol=0.001):
        raise DataError("Prepared image storage precision exceeded tolerance")
    save_npz(output, images=stored)
    meta = {
        **artifact_provenance(),
        "version": 2,
        "tensor_hash": file_hash(output),
        "empty_or_constant": np.argwhere(sd[:, :, 0, 0] <= 1e-8).tolist(),
        "qc_status": "passed",
        "shape": list(values.shape),
        "sequence_order": list(SEQUENCES),
        "source_hashes": {k: file_hash(v) for k, v in paths.items()},
        "config_hash": object_hash(asdict(config)),
        "original": original,
        "ras_affine": ref.affine.tolist(),
        "ras_shape": list(ref.shape),
        "bbox_low": low.tolist(),
        "bbox_high": high.tolist(),
        "z_coordinates_voxel": z_positions.tolist(),
        "slice_sampling": "rounded_full_t1_range",
        "z_coordinates_mm": nib.affines.apply_affine(
            ref.affine, np.column_stack([np.zeros(16), np.zeros(16), z_positions])
        )[:, 2].tolist(),
        "resized_shape": list(resized),
        "padding": padding,
        "support_fraction": fraction,
        "grayscale_convention": "nonzero_slice_channel_zscore_four_channels",
        "segmentation_used_for_input": False,
    }
    if segmentation:
        seg = resample_from_to(nib.load(segmentation), ref, order=0).get_fdata()
        sampled_seg = seg[crop][:, :, z_positions]
        meta["segmentation_labels"] = np.unique(seg).tolist()
        save_npz(output.with_name(output.stem + "_segmentation.npz"), segmentation=sampled_seg)
    write_json(output.with_suffix(".json"), meta)
    if not output.name.startswith("TCGA-") and not output.name.startswith("UCSF-"):
        return meta
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    for row in range(4):
        axes[row, 4].imshow(sampled[8, row].T, cmap="gray", origin="lower")
        axes[row, 4].axis("off")
        axes[row, 4].set_title("Raw centre")
        for col, slice_index in enumerate([0, 5, 8, 15]):
            axes[row, col].imshow(values[slice_index, row].T, cmap="gray", origin="lower")
            axes[row, col].set_title(f"{SEQUENCES[row]} z={z_positions[slice_index]:.1f}", fontsize=7)
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=120)
    plt.close(fig)
    return meta
