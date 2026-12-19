"""Freeze final refits before any evaluation on external observations."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from pact_gbm.training.study import MAIN, ABL, restore, youden, guard
from pact_gbm.training.design import configured, directory
from pact_gbm.training.engine import predict
from pact_gbm.models.registry import build_model
from pact_gbm.data.datasets import load_features
from pact_gbm.data.research_audit import csv
from pact_gbm.exceptions import DataError
from pact_gbm.utils.io import read_json, write_json
from pact_gbm.utils.hashing import file_hash, object_hash


def lock(study):
    root = directory(study)
    cfg = study.cfg
    path = root / "lock.json"
    if path.exists():
        ref = read_json(study.root / "locked.json")
        if ref["path"] != str(path) or ref["sha256"] != file_hash(path):
            raise DataError("Lock reference mismatch")
        return read_json(path)
    if study.root.name == "preflight":
        raise DataError("Exploratory protocol cannot be locked")
    if any(not (root / "oof" / f"{m}.csv").exists() for m in MAIN + ABL):
        raise DataError("Complete mandatory nested comparison and ablations before locking")
    from pact_gbm.evaluation.integrity import inspect_jobs

    inspect_jobs(study, study.cfg.path("results/tables"))
    decisions = {}
    for source in sorted((root / "oof").glob("*.csv")):
        m = source.stem
        rows = pd.read_csv(source, float_precision="round_trip")
        from pact_gbm.evaluation.manuscript import align

        d = align(rows, study.plan["ids"], cfg.experiments.split_seeds)
        selections = [
            read_json(root / f"{f['seed']}_{f['fold']}" / m / "selection.json")["best"]
            for f in study.plan["folds"]
        ]
        # Most frequent inner winner, ties resolve in prescribed split order.
        winner = max(selections, key=lambda r: sum(r["params"] == s["params"] for s in selections))
        decisions[m] = dict(
            params=winner["params"],
            epochs=int(np.median([s["epochs"] for s in selections])),
            threshold=youden(d.y, d.p),
            source_hash=file_hash(source),
            runs=[],
        )
    write_json(root / "decisions.json", decisions)
    for m, info in decisions.items():
        for seed in cfg.experiments.seeds:
            r = study.fit(
                configured(cfg, info["params"]),
                m,
                seed,
                study.plan["ids"],
                [],
                root / "final" / m / str(seed),
                epochs=info["epochs"],
                threshold=info["threshold"],
            )
            info["runs"].append({k: r[k] for k in ["run", "seed", "config_hash", "checkpoint_hash"]})
    result = dict(fingerprint=study.fingerprint, models=decisions)
    write_json(path, result)
    write_json(study.root / "locked.json", dict(path=str(path), sha256=file_hash(path)))
    return result


def external(study):
    cfg = study.cfg
    if guard(cfg)["external"] != "PASS":
        return {"status": "NEEDS_FILES", "reason": "UCSF-PDGM manifest and structural MRI absent"}
    ref = read_json(study.root / "locked.json")
    path = Path(ref["path"])
    if ref["sha256"] != file_hash(path) or path.parent != directory(study):
        raise DataError("Frozen protocol mismatch")
    frozen = read_json(path)
    if frozen["fingerprint"] != study.fingerprint:
        raise DataError("Frozen data/config mismatch")
    target = path.parent / "external"
    ledger = study.root / "external_receipt.json"
    if ledger.is_file() and read_json(ledger)["lock"] != ref:
        raise DataError("External evaluation already recorded for another protocol")
    if (target / "receipt.json").is_file():
        receipt = read_json(target / "receipt.json")
        if receipt["lock"] != ref or any(file_hash(target / k) != v for k, v in receipt["hashes"].items()):
            raise DataError("Changed external evaluation receipt or predictions")
        return receipt
    ids = sorted(i for i, r in study.records.items() if r["is_external"] and r["qc_status"] == "passed")
    if not cfg.data.external_manifest or not ids or len(ids) != guard(cfg)["counts"][-1]["total"]:
        raise DataError("Require complete verified external cohort")
    x = load_features(
        study.records, ids, cfg.model.weights_sha256, object_hash(cfg.as_dict()["preprocessing"])
    )
    predictions = {}
    for m, info in frozen["models"].items():
        model = build_model(configured(cfg, info["params"]), m).to(study.device)
        ps = []
        for r in info["runs"]:
            check = Path(r["run"]) / "best.pt"
            if file_hash(check) != r["checkpoint_hash"]:
                raise DataError("Locked checkpoint changed")
            restore(model, check)
            ps.append(softmax(predict(model, x, study.device).astype(float), axis=1)[:, 1])
        predictions[m] = np.stack(ps)
    for m, ps in predictions.items():
        info = frozen["models"][m]
        for j, r in enumerate(info["runs"]):
            csv(
                target / "seeds" / f"{m}_{r['seed']}.csv",
                dict(
                    patient_id=ids,
                    predicted_probability=ps[j],
                    true_label=study.y(ids),
                    **r,
                    model=m,
                    fold=-1,
                    cohort="UCSF-PDGM",
                    threshold=info["threshold"],
                    predicted_label=(ps[j] >= info["threshold"]).astype(int),
                    split_hash=study.plan["hash"],
                ),
            )
        p = ps.mean(0)
        csv(
            target / f"{m}.csv",
            dict(
                patient_id=ids,
                cohort="UCSF-PDGM",
                model=m,
                seed=-1,
                fold=-1,
                true_label=study.y(ids),
                predicted_probability=p,
                predicted_label=(p >= info["threshold"]).astype(int),
                threshold=info["threshold"],
                checkpoint_hash=object_hash(info["runs"]),
                config_hash=ref["sha256"],
                split_hash=study.plan["hash"],
            ),
        )
    result = dict(
        status="COMPLETE",
        lock=ref,
        patients=len(ids),
        hashes={p.name: file_hash(p) for p in target.glob("*.csv")},
    )
    write_json(target / "receipt.json", result)
    write_json(ledger, result)
    return result
