"""Evaluate only the frozen PACT-Kernel λ=4 ensemble on local UCSF-PDGM v5."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from pact_gbm.config import load_config
from pact_gbm.data.feature_cache import choose_device
from pact_gbm.data.research_audit import csv
from pact_gbm.evaluation.manuscript import bootstrap, wilson
from pact_gbm.evaluation.metrics import classification_metrics
from pact_gbm.exceptions import DataError, PactError
from pact_gbm.utils.hashing import file_hash, implementation_hash, object_hash
from pact_gbm.utils.io import read_json, write_json
from pact_transfer import external
from pact_transfer.model import predict_primary

# Fixed before examining external performance. Do not follow latest_routing.json.
PROTOCOL = "864d68a4c810c4ccca0cf3324b93894db7cab7de4ea07c4c5201d697b77fb6e1"
SUMMARY = "8d95f4b635fdc7a2d43d25b66475c8abfd1e9923b8803ab0590bade9ebe8bf4a"
ENSEMBLE = "0e0c95b48cfa04f11142eb2fae3efcc4d4f0893898d855b37642e4eb70029d70"


def frozen(cfg):
    base = cfg.path("results/pact") / PROTOCOL[:16]
    manifest = read_json(base / "protocol.json")
    plan = read_json(base / "splits.json")
    code = {p.name: file_hash(p) for p in Path(external.__file__).parent.glob("*.py")}
    if (
        manifest.pop("protocol") != PROTOCOL
        or object_hash(manifest) != PROTOCOL
        or file_hash(base / "summary.json") != SUMMARY
        or manifest["ranking_strength"] != 4
        or manifest["threshold"] != 0.5
        or manifest["code"] != code
        or manifest["dependencies"] != implementation_hash()
        or cfg.synthetic
        or cfg.data.external_manifest
        or cfg.as_dict()["preprocessing"] != manifest["preprocessing"]
        or cfg.model.weights_sha256 != manifest["weights_sha256"]
        or file_hash(cfg.path(cfg.model.weights)) != cfg.model.weights_sha256
        or plan.pop("hash") != manifest["split"]
        or object_hash(plan) != manifest["split"]
    ):
        raise DataError("Frozen internal protocol, code, weights or splits changed")
    paths = {}
    for f in plan["folds"]:
        tag = f"{f['seed']}_{f['fold']}"
        paths[tag] = base / "folds" / tag / "pact.npz"
    if len(paths) != 25 or object_hash({k: file_hash(p) for k, p in paths.items()}) != ENSEMBLE:
        raise DataError("Expected the 25 original PACT-Kernel checkpoints")
    return base, paths, read_json(base / "summary.json")["metrics"]["pact"], set(plan["ids"] + plan["genes"])


def ensemble(paths, x):
    scores = []
    for path in paths.values():
        with np.load(path, allow_pickle=False) as state:
            scores.append(predict_primary(x, state))
    return np.mean(scores, axis=0)


def report(out, internal, records, p, bad, protocol, *, name="PACT-Kernel"):
    ids = [r["patient_id"] for r in records]
    y = np.array([r["label"] for r in records])
    if len(set(ids)) != len(ids) or set(y) != {0, 1}:
        raise DataError("Expected distinct patients and both UCSF classes after QC")
    m = classification_metrics(y, p)
    decision = (p >= 0.5).astype(int)
    row = dict(
        model=name,
        correct=m["tp"] + m["tn"],
        **m,
        accuracy_ci=wilson(m["tp"] + m["tn"], len(y)),
        auroc_ci=np.quantile(bootstrap(y, p, 2000), [0.025, 0.975]),
        internal_accuracy=internal["accuracy"],
        internal_auroc=internal["auroc"],
        delta_auroc=m["auroc"] - internal["auroc"],
    )
    csv(out / "T08_external.csv", [row])
    csv(
        out / "predictions.csv", pd.DataFrame(dict(patient_id=ids, label=y, probability=p, decision=decision))
    )
    csv(out / "qc_exclusions.csv", bad, columns=["patient_id", "reason"])
    frames = {name: pd.DataFrame(dict(y=y, p=p, decision=decision), index=ids)}
    external.confusion_panel(out, frames)
    external.curves(out, frames, f"UCSF-PDGM · {name}", "S07_external")
    write_json(
        out / "summary.json", dict(protocol=protocol, passed=len(y), qc_excluded=len(bad), metrics=row)
    )
    print(
        f"QC {len(y)}/{len(y) + len(bad)} | correct {row['correct']}/{len(y)} | accuracy {m['accuracy']:.2%} | AUROC {m['auroc']:.4f} | sensitivity {m['sensitivity']:.2%} | specificity {m['specificity']:.2%}"
    )
    print(out / "T08_external.csv")


def evaluate(cfg, dry_run):
    base, paths, internal, training = frozen(cfg)
    records, hashes, root = external.audit(cfg)
    if training.intersection(r["patient_id"] for r in records):
        raise DataError("Internal and UCSF IDs overlap")
    device = str(choose_device(cfg))
    signature = object_hash([hashes, base.name, device, str(torch.__version__)])[:16]
    protocol = dict(
        internal=PROTOCOL,
        ensemble=ENSEMBLE,
        models=len(paths),
        threshold=0.5,
        evaluator=file_hash(Path(__file__)),
        revision=external.REV,
        source=external.SOURCE,
        source_hash=object_hash(hashes),
        device=device,
        torch=str(torch.__version__),
        candidates=len(records),
    )
    out = base / "external_kernel" / object_hash(protocol)[:16]
    print(f"Verified {len(paths)} PACT-Kernel models | {device} | {out}", flush=True)
    if dry_run:
        return
    write_json(out / "protocol.json", protocol)
    good, x, bad = external.features(cfg, records, hashes, root, cfg.path("artifacts/ucsf") / signature)
    report(out, internal, good, ensemble(paths, x), bad, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check frozen models and metadata without voxel QC or predictions",
    )
    args = parser.parse_args()
    try:
        torch.set_num_threads(2)
        with threadpool_limits(1, user_api="blas"):
            evaluate(load_config("configs/pact.yaml"), args.dry_run)
    except (PactError, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"UCSF: {error}\n")


if __name__ == "__main__":
    main()
