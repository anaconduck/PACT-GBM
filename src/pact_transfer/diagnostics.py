"""Descriptive diagnostics computed after all OOF predictions are committed."""

import numpy as np
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from pact_gbm.data.pathway_scoring import FoldPathwayTransform
from pact_gbm.transfer.anchor_regressor import AnchorRegressor
from pact_gbm.transfer.residual_targets import ResidualTargetBuilder
from .figures import save
from .baselines import rna_input


def pathway_probe(study, fit, test, seed):
    pairs = [i for i in fit if i in study.rna]
    keys = pairs + study.plan["genes"]
    train = study.raw(keys)
    raw, mask = study.raw(test)
    transform = FoldPathwayTransform().fit(keys, *train)
    values, valid = transform.transform(*train)
    center = ResidualTargetBuilder().fit(values, study.y(keys), keys, valid)
    residual, ok = center.transform(values, study.y(keys), valid)
    n = len(pairs)
    model = AnchorRegressor(alpha=10).fit(
        np.stack([study.descriptors[i] for i in pairs]), residual[:n], ok[:n], pairs
    )
    estimates, available = model.predict(np.stack([study.descriptors[i] for i in test]))
    observed, measured = transform.transform(raw, mask)
    truth, m = center.transform(observed, study.y(test), measured)
    rows = []
    for a, b in zip(*np.where(available & m), strict=True):
        rows.append([test[a], study.names[b], truth[a, b], estimates[a, b]])
    x, scaling = rna_input(np.where(train[1], train[0], np.nan))
    held, _ = rna_input(np.where(mask, raw, np.nan), scaling)
    predictions = []
    for name, clf in (
        ("rna_only", LogisticRegression(max_iter=2000)),
        ("rna_svm_rbf", SVC(kernel="rbf", probability=True, random_state=seed)),
        ("rna_forest", RandomForestClassifier(n_estimators=128, random_state=seed, n_jobs=1)),
    ):
        clf.fit(x, study.y(keys))
        predictions.extend(
            dict(model=name, patient_id=i, p=p, seed=seed)
            for i, p in zip(test, clf.predict_proba(held)[:, 1], strict=True)
        )
    return rows, predictions


def sensitivity(study, loc, fold):
    x = np.stack([study.descriptors[k] for k in fold["test"]])
    if x.shape[1] != 1997:
        return []
    with np.load(loc / "pact.npz", allow_pickle=False) as state:
        from .model import predict_primary

        base = predict_primary(x, state)
        rows = []
        for label, start, end in (
            ("ResNet18", 0, 896),
            ("Contrast and spatial", 896, 1280),
            ("Focal", 1280, 1700),
            ("Context", 1700, 1997),
        ):
            replaced = x.copy()
            replaced[:, start:end] = state["center"][start:end]
            delta = base - predict_primary(replaced, state)
            rows.extend(
                dict(patient_id=k, seed=fold["seed"], fold=fold["fold"], group=label, delta=p)
                for k, p in zip(fold["test"], delta, strict=True)
            )
    return rows


def cohort_diagrams(folder, subjects):
    count = subjects.modality.value_counts()
    p, m, r = (int(count.get(k, 0)) for k in ("MRI+RNA", "MRI", "RNA"))
    panels = {
        "F02_selection": (
            [
                (0.5, 0.88, f"Eligible internal patients   n = {len(subjects)}"),
                (0.17, 0.58, f"MRI only   n = {m}"),
                (0.5, 0.58, f"Paired MRI + RNA   n = {p}"),
                (0.83, 0.58, f"RNA only   n = {r}"),
                (0.19, 0.22, f"Full MRI evaluation\nT4–T6   n = {p + m}"),
                (0.52, 0.22, f"Paired evaluation\nT2–T3 and T7   n = {p}"),
                (0.83, 0.22, "Training bank only"),
            ],
            [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (2, 5), (3, 6)],
        ),
        "F03_representation": (
            [
                (0.22, 0.88, "MRI · T1, T1ce, T2, FLAIR"),
                (0.22, 0.62, "RAS · brain crop · normalization"),
                (0.22, 0.36, "16 slices · frozen ResNet18 + spatial features"),
                (0.22, 0.10, "1,997 MRI descriptors · fit scaling"),
                (0.76, 0.88, "Primary tumour · log expression"),
                (0.76, 0.62, "50 Hallmark means + validity masks"),
                (0.76, 0.36, "Training standardization · class residuals"),
                (0.76, 0.10, "Cross-fitted reliability · pair costs"),
            ],
            [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)],
        ),
    }
    for name, (nodes, edges) in panels.items():
        fig = Figure(figsize=(11, 4.4), layout="constrained")
        ax = fig.subplots()
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        for a, b in edges:
            ax.annotate(
                "",
                nodes[b][:2],
                nodes[a][:2],
                arrowprops=dict(arrowstyle="->", shrinkA=18, shrinkB=22, color="#38536a"),
            )
        for x, y, label in nodes:
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                color="white",
                bbox=dict(boxstyle="round,pad=.65", fc="#16556f" if y > 0.5 else "#237568", ec="none"),
            )
        save(fig, folder, name)


def overview(folder, subjects):
    fig = Figure(figsize=(11, 4), layout="constrained")
    ax = fig.subplots()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    cohort_diagrams(folder, subjects)
    boxes = [
        (0.1, 0.78, "MRI"),
        (0.36, 0.78, "Spatial features"),
        (0.65, 0.78, "Adaptive RBF"),
        (0.9, 0.78, "GBM score"),
        (0.1, 0.22, "RNA"),
        (0.36, 0.22, "Pathway residuals"),
        (0.65, 0.22, "Weighted partial OT"),
        (0.9, 0.22, "Ranking"),
    ]
    for i, (x, y, t) in enumerate(boxes):
        ax.text(
            x,
            y,
            t,
            ha="center",
            va="center",
            color="white",
            bbox=dict(boxstyle="round,pad=.7", fc="#16556f" if i < 4 else "#237568", ec="none"),
        )
        if i % 4:
            ax.annotate("", (x - 0.086, y), (boxes[i - 1][0] + 0.09, y), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", (0.63, 0.3), (0.39, 0.7), arrowprops=dict(arrowstyle="->", linestyle="--"))
    ax.text(0.35, 0.49, "Cross-fitted Ridge", ha="center")
    ax.annotate("", (0.68, 0.7), (0.89, 0.3), arrowprops=dict(arrowstyle="->"))
    ax.text(0.89, 0.49, "Training only", ha="center")
    ax.set_title("PACT · MRI inference and privileged training signals")
    save(fig, folder, "F01_architecture")
    fig = Figure(figsize=(7, 4), layout="constrained")
    counts = subjects.groupby(["modality", "subtype"]).size().unstack(fill_value=0)
    ax = fig.subplots()
    counts.plot.barh(stacked=True, ax=ax, color=["#336e80", "#da8436", "#67a986"])
    ax.set(xlabel="Unique patients", ylabel="", title="Internal cohort · modality availability")
    save(fig, folder, "cohort")


def confusion_panel(folder, frames):
    from sklearn.metrics import confusion_matrix

    cols = min(4, len(frames))
    rows = (len(frames) + cols - 1) // cols
    fig = Figure(figsize=(3 * cols, 3 * rows + 0.45), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False).flatten()
    for ax, (name, g) in zip(axes, frames.items()):
        cm = confusion_matrix(g.y, g.decision, labels=[0, 1])
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, vmin=0, vmax=1, cmap="Blues")
        for i, j in np.ndindex(2, 2):
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n{rate[i, j]:.1%}",
                ha="center",
                va="center",
                color="white" if rate[i, j] > 0.55 else "#162743",
            )
        ax.set(title=name, xlabel="Predicted", ylabel="Observed")
        for tick in (ax.set_xticks, ax.set_yticks):
            tick([0, 1], ["Non-GBM", "GBM"])
    for ax in axes[len(frames) :]:
        ax.axis("off")
    fig.suptitle("Patients and row percentages · threshold 0.5")
    save(fig, folder, "confusion_all")


def image_sensitivity(cfg, base, folders):
    """Recompute image features for one deterministic example per available outcome."""
    from dataclasses import replace
    from pact_gbm.data.feature_cache import choose_device
    from pact_gbm.data.manifests import read_manifest
    from pact_gbm.models.mri_encoder import MRIEncoder
    from pact_gbm.utils.io import read_json
    from pact_gbm.utils.hashing import array_hash, file_hash
    from pact_gbm.exceptions import DataError
    from .external import encode
    from .model import predict_primary

    plan = read_json(base / "splits.json")
    protocol = read_json(base / "protocol.json")
    records = {r["patient_id"]: r for r in read_manifest(cfg.derived / "manifests/patients.json")}
    encoder = (
        MRIEncoder(replace(cfg.model, feature_set="multiscale_contrast"), cfg.path(cfg.model.weights))
        .to(choose_device(cfg))
        .eval()
    )
    cases = {}
    for cut, folder in zip(plan["folds"], folders, strict=True):
        if cut["seed"] != plan["folds"][0]["seed"]:
            continue
        scores = read_json(folder / "complete.json")["body"]["scores"]["pact"]
        for pid, p in zip(cut["test"], scores, strict=True):
            y = records[pid]["label"]
            group = ("T" if (p >= 0.5) == y else "F") + ("P" if p >= 0.5 else "N")
            cases.setdefault(group, (pid, p, folder))
    fig = Figure(figsize=(12, 2.7 * len(cases)), layout="constrained")
    axes = fig.subplots(len(cases), 5, squeeze=False)
    provenance = []
    for row, (group, (pid, p, folder)) in enumerate(sorted(cases.items())):
        with np.load(records[pid]["prepared_path"], allow_pickle=False) as data:
            images = data["images"].astype(np.float32)
        original = encode(images, encoder)
        if array_hash(original) != protocol["descriptors"][pid]:
            raise DataError("Image replay failed. Check cached features, device and input.")
        index = 8
        with np.load(folder / "pact.npz", allow_pickle=False) as state:
            if not np.isclose(predict_primary(original[None], state)[0], p, atol=1e-10, rtol=0):
                raise DataError("OOF probability mismatch")
            delta = np.zeros((4, 4))
            for i, j in np.ndindex(4, 4):
                masked = images.copy()
                region = masked[index, :, i * 56 : (i + 1) * 56, j * 56 : (j + 1) * 56]
                region[:] = np.where(region != 0, 1e-6, 0)
                delta[i, j] = p - predict_primary(encode(masked, encoder)[None], state)[0]
        for k, label in enumerate(["T1", "T1ce", "T2", "FLAIR"]):
            axes[row, k].imshow(images[index, k].T, origin="lower", cmap="gray")
            axes[row, k].set_title(f"{group} · {label}")
        scale = max(abs(delta).max(), 1e-6)
        im = axes[row, 4].imshow(delta.T, origin="lower", cmap="RdBu_r", vmin=-scale, vmax=scale)
        axes[row, 4].set_title(f"Δp · original {p:.3f}")
        fig.colorbar(im, ax=axes[row, 4])
        for ax in axes[row]:
            ax.axis("off")
        provenance.append(
            dict(
                group=group,
                patient_id=pid,
                fold=folder.name,
                model_hash=file_hash(folder / "pact.npz"),
                index=index,
                probability=p,
                delta=delta,
            )
        )
        print(f"Occlusion {group} complete", flush=True)
    from pact_gbm.utils.io import write_json

    save(fig, base / "explanation", "occlusion")
    write_json(base / "explanation/provenance.json", provenance)
