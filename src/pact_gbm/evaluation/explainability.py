from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from scipy.ndimage import map_coordinates

from pact_gbm.exceptions import DataError
from pact_gbm.utils.io import save_npz, write_json


def explain(model, images: torch.Tensor, output: Path, provenance: dict, pathway: int | None = None) -> dict:
    if len(images) != 1 or images.shape[1:] != (16, 4, 224, 224):
        raise DataError("Explanation requires one prepared [1,16,4,224,224] patient")
    if not provenance.get("checkpoint_hash") or not provenance.get("patient_id"):
        raise DataError("Explanation requires actual checkpoint and patient provenance")
    device = next(model.parameters()).device
    model.eval()
    maps, activations = [], []

    def capture(_module, _inputs, value):
        value.retain_grad()
        activations.append(value)

    handle = model.mri.backbone.layer4.register_forward_hook(capture)
    x = images.to(device).float().detach().requires_grad_(True)
    try:
        with torch.enable_grad():
            flat = x.reshape(-1, 4, 224, 224)
            features = []
            # Tiny chunks bound explanation activation memory; gradients remain enabled.
            for start in range(0, len(flat), 4):
                features.append(model.mri.slice_features(flat[start : start + 4]))
            cache = torch.cat(features).reshape(1, 16, model.mri.config.feature_width)
            if pathway is None:
                scalar = model.predict_mri(features=cache)["logits"][0, 1]
                target = "MRI-only_GBM_classification_GradCAM"
            else:
                if not 0 <= pathway < 50:
                    raise DataError("Pathway index must be in [0,49]")
                scalar = model.forward_train({"features": cache})["aux"][0, pathway]
                convention = (
                    "absolute_standardized_pathway"
                    if model.method in {"paired_absolute_pathway", "no_class_residual"}
                    else (
                        "class_prototype"
                        if model.method == "class_prototype"
                        else (
                            "random_control_target"
                            if model.method == "random_targets"
                            else "pathway_residual"
                        )
                    )
                )
                target = f"{convention}_{pathway}_GradCAM"
            model.zero_grad(set_to_none=True)
            scalar.backward()
            gradient_norm = sum(float(a.grad.abs().sum()) for a in activations if a.grad is not None)
            if gradient_norm <= 0:
                raise DataError("No nonzero gradient reached ResNet layer4")
            for a in activations:
                weights = a.grad.mean(dim=(2, 3), keepdim=True)
                cam = torch.relu((weights * a).sum(1, keepdim=True))
                maps.append(
                    functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
                    .detach()
                    .cpu()
                )
        cam = torch.cat(maps).reshape(16, 1, 224, 224).expand(-1, 4, -1, -1).numpy()
        gradient_input = (x.grad * x).detach().cpu().numpy()[0]
        save_npz(output, gradcam=cam, gradient_times_input=gradient_input)
        metadata = {
            **provenance,
            "target": target,
            "layer4_gradient_norm": gradient_norm,
            "cam_scope": "joint four-channel map repeated for overlays",
            "coverage": "16 sampled slices only; unsampled voxels are unobserved",
            "absent_gene_path": "zero_representation_fixed_mask",
        }
        write_json(output.with_suffix(".json"), metadata)
        import matplotlib.pyplot as plt
        import pandas as pd
        from pact_gbm.evaluation.plots import save_figure

        fig, axes = plt.subplots(2, 4, figsize=(10, 5))
        source = images.detach().cpu().numpy()[0]
        figure_rows = []
        for sequence, name in enumerate(["T1", "T1ce", "T2", "FLAIR"]):
            slice_index = 8
            axes[0, sequence].imshow(source[slice_index, sequence].T, cmap="gray", origin="lower")
            axes[1, sequence].imshow(source[slice_index, sequence].T, cmap="gray", origin="lower")
            attribution = cam[slice_index, sequence]
            axes[1, sequence].imshow(attribution.T, cmap="hot", origin="lower", alpha=0.5)
            axes[0, sequence].set_title(f"{name}; sampled slice {slice_index}")
            for row in [0, 1]:
                axes[row, sequence].axis("off")
            figure_rows.append(
                {
                    "sequence": name,
                    "sampled_slice_index": slice_index,
                    "map_npz": str(output),
                    "prepared_path": provenance.get("prepared_path"),
                    "target": target,
                    "map_min": float(attribution.min()),
                    "map_max": float(attribution.max()),
                }
            )
        fig.suptitle(target)
        save_figure(fig, output.with_name(output.stem + "_panel"), pd.DataFrame(figure_rows), metadata)
        return metadata
    finally:
        handle.remove()


def map_to_volume(cams: np.ndarray, preprocessing: dict) -> tuple[np.ndarray, np.ndarray]:
    """Restore sampled maps to canonical RAS voxels with explicit coverage mask."""
    low, high = np.asarray(preprocessing["bbox_low"]), np.asarray(preprocessing["bbox_high"])
    shape = tuple(preprocessing["ras_shape"])
    volume, support = np.zeros(shape, np.float32), np.zeros(shape, bool)
    left, right, top, bottom = preprocessing["padding"]
    for index, z in enumerate(preprocessing["z_coordinates_voxel"]):
        image = cams[index].mean(0) if cams[index].ndim == 3 else cams[index]
        cropped = image[
            top : image.shape[0] - bottom if bottom else None,
            left : image.shape[1] - right if right else None,
        ]
        xx, yy = np.meshgrid(
            np.linspace(0, cropped.shape[0] - 1, high[0] - low[0]),
            np.linspace(0, cropped.shape[1] - 1, high[1] - low[1]),
            indexing="ij",
        )
        restored = map_coordinates(cropped, [xx, yy], order=1)
        iz = int(round(z))
        volume[low[0] : high[0], low[1] : high[1], iz] = restored
        support[low[0] : high[0], low[1] : high[1], iz] = True
    return volume, support


def explain_run(run: Path, patient_id: str, pathway: int | None = None) -> dict:
    import nibabel as nib
    from pact_gbm.data.manifests import read_manifest
    from pact_gbm.evaluation.evaluate import load_trained
    from pact_gbm.utils.io import read_json

    model, info, config = load_trained(run)
    if pathway is not None:
        if not 0 <= pathway < 50:
            raise DataError("Pathway index must be in [0,49]")
        with np.load(run / "targets.npz") as bank:
            paired_support = bank["paired"] & (config.training.lambda_pair > 0)
            unpaired_support = (
                (~bank["paired"]) & (bank["confidence"] > 0) & (config.training.lambda_unpaired > 0)
            )
            if (
                bank["weights"][pathway] <= 0
                or not (bank["mask"][:, pathway] & (paired_support | unpaired_support)).any()
            ):
                raise DataError(
                    "Requested pathway has no trained auxiliary support; attribution would describe an untrained target"
                )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    records = {r["patient_id"]: r for r in read_manifest(config.derived / "manifests/patients.json")}
    record = records[patient_id]
    if record["qc_status"] != "passed":
        raise DataError("Explanation requires QC-passed MRI")
    prepared = Path(record["prepared_path"])
    with np.load(prepared) as obj:
        images = torch.from_numpy(obj["images"].astype(np.float32))[None]
    target = (
        run
        / "explanations"
        / (patient_id + (f"_pathway_{pathway}" if pathway is not None else "_classification") + ".npz")
    )
    meta = read_json(prepared.with_suffix(".json"))
    result = explain(
        model,
        images,
        target,
        {
            "patient_id": patient_id,
            "checkpoint_hash": info["checkpoint_hash"],
            "synthetic": info["synthetic"],
            "prepared_path": str(prepared),
            "preprocessing": meta,
        },
        pathway,
    )
    with np.load(target) as obj:
        volume, support = map_to_volume(obj["gradcam"], meta)
    nib.save(nib.Nifti1Image(volume, np.asarray(meta["ras_affine"])), target.with_suffix(".nii.gz"))
    nib.save(
        nib.Nifti1Image(support.astype(np.uint8), np.asarray(meta["ras_affine"])),
        target.with_name(target.stem + "_support.nii.gz"),
    )
    return result
