from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from pact_gbm.config import Config
from pact_gbm.data.manifests import read_manifest
from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import object_hash
from pact_gbm.utils.io import read_json, write_json


def assert_disjoint(*groups: list[str]) -> None:
    seen = set()
    for group in groups:
        if len(set(group)) != len(group) or seen & set(group):
            raise DataError("Patient leakage or duplicate IDs across partitions")
        seen.update(group)


def make_splits(config: Config) -> dict:
    records = read_manifest(config.derived / "manifests/patients.json")
    mri = [r for r in records if r["qc_status"] == "passed" and r["eligibility_status"] == "eligible_pending_qc" and not r["is_external"]]
    counts = Counter(r["label"] for r in mri)
    folds = config.experiments.folds
    if set(counts) != {0, 1} or min(counts.values()) < folds:
        raise DataError(f"Cannot form {folds} folds; QC-passed MRI class counts={dict(counts)}. Complete preprocessing or explicitly change protocol.")
    volume_owner = {}
    for rec in mri:
        for digest in rec.get("volume_hashes", {}).values():
            if digest in volume_owner and volume_owner[digest] != rec["patient_id"]:
                raise DataError(f"Duplicate volume across patients: {volume_owner[digest]} and {rec['patient_id']}")
            volume_owner[digest] = rec["patient_id"]
    ids = np.asarray([r["patient_id"] for r in mri])
    y = np.asarray([r["label"] for r in mri])
    subtypes = np.asarray([r["subtype"] for r in mri])
    stratification = "subtype" if min(Counter(subtypes).values()) >= folds else "binary"
    stratify = subtypes if stratification == "subtype" else y
    gene_only = sorted(r["patient_id"] for r in records if r["rna_sample_id"] and not r["sequences"]
                       and r["eligibility_status"] == "eligible_pending_qc" and not r["is_external"])
    external = sorted(r["patient_id"] for r in records if r["is_external"])
    result = {"split_seed": config.experiments.split_seed, "stratification": stratification,
              "patient_ids": ids.tolist(), "folds": [], "external_ids": external}
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=config.experiments.split_seed)
    for fold, (outer, test) in enumerate(splitter.split(ids, stratify, groups=ids)):
        try:
            fit, val = train_test_split(outer, test_size=config.experiments.validation_fraction,
                                       random_state=config.experiments.split_seed+fold, stratify=y[outer])
        except ValueError as error:
            raise DataError(f"Invalid fit/validation split in fold {fold}: {error}") from error
        for indices in [fit, val, test]:
            if len(set(y[indices])) != 2:
                raise DataError("Each fit/validation/test partition must contain both classes")
        assert_disjoint(ids[fit].tolist(), ids[val].tolist(), ids[test].tolist(), gene_only, external)
        permitted_rna = set(ids[fit]) | set(gene_only)
        rna_ids = sorted(r["patient_id"] for r in records if r["patient_id"] in permitted_rna and r["rna_sample_id"])
        result["folds"].append({"fold": fold, "fit_ids": sorted(ids[fit].tolist()), "validation_ids": sorted(ids[val].tolist()),
                                "test_ids": sorted(ids[test].tolist()), "rna_fit_ids": rna_ids,
                                "counts": {name: dict(Counter(str(v) for v in y[idx])) for name, idx in [("fit", fit), ("validation", val), ("test", test)]}})
    result["hash"] = object_hash(result)
    path = config.derived / "splits/splits.json"
    if path.exists() and read_json(path) != result:
        raise DataError("Existing immutable split differs. Use a new derived directory for the revised cohort/protocol.")
    write_json(path, result)
    return result
