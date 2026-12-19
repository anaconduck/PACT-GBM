import csv
import gzip
import socket
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

from pact_gbm.config import Config
from pact_gbm.data.audit import audit
from pact_gbm.data.feature_cache import extract_features
from pact_gbm.data.prepare import prepare
from pact_gbm.data.splits import make_splits
from pact_gbm.evaluation.evaluate import export_mri
from pact_gbm.exceptions import DataError
from pact_gbm.training.engine import train
from pact_gbm.utils.io import write_json
from pact_gbm.utils.reproducibility import seed_everything


def create_fixture(root: Path, n_mri: int = 36, n_gene_only: int = 4) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(193)
    patients = [f"TCGA-ZZ-{i:04d}" for i in range(n_mri + n_gene_only)]
    genes = [f"GENE{i:03d}" for i in range(80)]
    labels = np.r_[np.repeat([0, 1], [n_mri // 2, n_mri - n_mri // 2]), np.arange(n_gene_only) % 2]
    with (root / "labels.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "label", "partition", "mri", "histo"])
        for i, pid in enumerate(patients):
            writer.writerow([pid, "gbm" if labels[i] else "astro", "synthetic", int(i < n_mri), 0])
    with (root / "clinical.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            ["sampleID", "age_at_initial_pathologic_diagnosis", "history_of_neoadjuvant_treatment"]
        )
        writer.writerows([[p + "-01", 40, "No"] for p in patients])
    measured = [i for i in range(len(patients)) if n_mri < 18 or i >= n_mri or i % 9 != 0]
    latent = rng.uniform(-1, 1, len(patients))
    with gzip.open(root / "expression.tsv.gz", "wt") as f:
        f.write("sample\t" + "\t".join(patients[i] + "-01" for i in measured) + "\n")
        values = rng.normal(6, 0.3, (len(genes), len(measured))) + latent[measured]
        for gene, row in zip(genes, values):
            f.write(gene + "\t" + "\t".join(map(str, row)) + "\n")
    with (root / "hallmark.gmt").open("w") as f:
        for m in range(50):
            selected = [genes[(m + i) % len(genes)] for i in range(8)]
            f.write(f"HALLMARK_SYNTHETIC_{m:02d}\tsynthetic\t" + "\t".join(selected) + "\n")
    grid = np.indices((20, 22, 18))
    support = ((grid[0] - 10) / 7) ** 2 + ((grid[1] - 11) / 8) ** 2 + ((grid[2] - 9) / 6) ** 2 < 1
    for i, pid in enumerate(patients[:n_mri]):
        folder = root / pid
        folder.mkdir(exist_ok=True)
        for sequence in ["t1", "t1Gd", "t2", "flair"]:
            volume = np.where(
                support,
                rng.normal(100, 10, support.shape)
                + grid[0] * 2
                + labels[i] * grid[1]
                + latent[i] * grid[1] * 4,
                0,
            ).astype(np.float32)
            nib.save(
                nib.Nifti1Image(volume, np.diag([-1.0, -1.0, 1.0, 1.0])),
                folder / f"{pid}_2020.01.01_{sequence}.nii.gz",
            )
    write_json(root / "fixture_version.json", {"version": 2, "synthetic": True})
    return {"patient_ids": patients, "mri": n_mri, "gene_only": n_gene_only, "synthetic": True}


def run_smoke(config: Config, device: str = "cpu") -> dict:
    if not config.synthetic:
        raise DataError("Smoke requires synthetic=true and outputs/smoke confinement")
    current = deepcopy(config)
    base = current.path(current.output) / f"epochs_{min(2, current.training.max_epochs)}"
    current.output = str(base)
    current.data.root = str(base / "fixture/raw")
    current.data.derived = str(base / "fixture/derived")
    current.data.labels = current.data.clinical = current.data.expression = current.data.hallmark = None
    current.data.labels_confirmed = current.data.expression_confirmed = True
    current.data.label_source = "synthetic_fixture_not_medical_diagnosis"
    current.model.device = device
    current.experiments.seeds = [17]
    current.experiments.folds = 2
    current.training.max_epochs = min(current.training.max_epochs, 2)
    current.training.teacher_epochs = 2
    seed_everything(17)
    torch.set_num_threads(4)
    if not (Path(current.data.root) / "fixture_version.json").exists():
        create_fixture(Path(current.data.root))
    with patch.object(
        socket.socket, "connect", side_effect=AssertionError("Network forbidden in offline smoke")
    ):
        audited = audit(current)
        prepared = prepare(current)
        extracted = extract_features(current)
        splits = make_splits(current)
        baseline = train(
            current,
            "adapted_mm_moe",
            0,
            17,
            resume=(base / "runs/adapted_mm_moe/fold_0_seed_17_anchors_1.00/last.pt").exists(),
        )
        pact = train(
            current,
            "pact_gbm",
            0,
            17,
            resume=(base / "runs/pact_gbm/fold_0_seed_17_anchors_1.00/last.pt").exists(),
        )
        extra = {
            m: train(
                current, m, 0, 17, resume=(base / f"runs/{m}/fold_0_seed_17_anchors_1.00/last.pt").exists()
            )["run_dir"]
            for m in ("mri_only", "generic_paired_kd")
        }
        exported = export_mri(Path(pact["run_dir"]))
    result = {
        "synthetic": True,
        "device": device,
        "audit_status": audited["status"],
        "prepared_count": len(prepared["prepared"]),
        "feature_extraction": extracted,
        "split_hash": splits["hash"],
        "baseline_run": baseline["run_dir"],
        "pact_run": pact["run_dir"],
        "extra_runs": extra,
        "export": exported,
        "network_calls": 0,
        "research_results": False,
    }
    write_json(base / "smoke_result.json", result)
    return result
