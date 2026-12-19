from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from pact_gbm.data.manifests import write_manifest
from pact_gbm.schemas import PatientManifest
from pact_gbm.training.checkpoints import load_checkpoint
from pact_gbm.training.engine import train
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.utils.io import save_npz, write_json


def test_external_labels_expression_cannot_change_training(config):
    rng = np.random.default_rng(102)
    ids = [f"TCGA-ZZ-{i:04d}" for i in range(12)]
    labels = np.repeat([0, 1], 6)
    records = []
    for i, pid in enumerate(ids):
        path = config.derived / "features" / (pid+".npz")
        save_npz(path, features=rng.normal(size=(16, 512)).astype(np.float32))
        write_json(path.with_suffix(".json"), {"feature_hash": file_hash(path), "inputs": {"patient_id": pid,
                   "preprocessing": {"config_hash": object_hash(config.as_dict()["preprocessing"])}}})
        rec = PatientManifest(patient_id=pid, label=int(labels[i]), subtype="gbm" if labels[i] else "astro",
                              feature_path=str(path), qc_status="passed", rna_sample_id=pid+"-01")
        records.append(rec.as_dict())
    external = PatientManifest(patient_id="UCSF-PDGM-0001", label=0, is_external=True).as_dict()
    records.append(external)
    write_manifest(config.derived / "manifests/patients.json", records, {"synthetic_feature_fixture": True})
    fit, val, test = [ids[i] for i in [0, 1, 2, 3, 6, 7, 8, 9]], [ids[4], ids[10]], [ids[5], ids[11]]
    split = {"folds": [{"fold": 0, "fit_ids": fit, "validation_ids": val, "test_ids": test, "rna_fit_ids": fit}],
             "external_ids": [external["patient_id"]]}
    split["hash"] = object_hash(split)
    write_json(config.derived / "splits/splits.json", split)
    scores = rng.normal(size=(13, 50))
    rna_ids = ids+[external["patient_id"]]
    all_labels = np.r_[labels, 0]

    def save_rna():
        save_npz(config.derived / "expression/pathways.npz", scores=scores, mask=np.ones_like(scores, bool),
                 ids=np.asarray(rna_ids), labels=all_labels, names=np.asarray([f"H{i}" for i in range(50)]))
        write_json(config.derived / "expression/pathways.json", {"config_hash": object_hash(config.as_dict()["data"]),
                   "pathways_hash": file_hash(config.derived / "expression/pathways.npz"), "synthetic_feature_fixture": True})

    save_rna()
    config.training.max_epochs = 1
    first = train(config, "pact_gbm", 0, 17)
    original = load_checkpoint(Path(first["run_dir"]) / "best.pt")["model"]
    scores[-1] = 1e8
    all_labels[-1] = 1
    records[-1]["label"] = 1
    write_manifest(config.derived / "manifests/patients.json", records, {"synthetic_feature_fixture": True})
    save_rna()
    second_config = deepcopy(config)
    second_config.output = "outputs/smoke/second_training"
    second = train(second_config, "pact_gbm", 0, 17)
    modified = load_checkpoint(Path(second["run_dir"]) / "best.pt")["model"]
    for name in original:
        torch.testing.assert_close(original[name], modified[name], atol=0, rtol=0)
    assert first["expression_fit_hash"] == second["expression_fit_hash"]
