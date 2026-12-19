"""Check saved membership, target and teacher evidence without training."""

from collections import Counter
import numpy as np
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.exceptions import DataError
from pact_gbm.training.design import directory
from pact_gbm.training.branch_weights import branch_plan
from pact_gbm.utils.hashing import file_hash, object_hash
from pact_gbm.training.operating_point import CHECKPOINTS
from pact_gbm.utils.io import read_json, write_json
from pact_gbm.data.research_audit import csv


def verify_job(run, outer, allowed_rna):
    done = read_json(run / "complete.json")
    fit, val = done["fit"], done["val"]
    test = outer["test"]
    assert_disjoint(fit, val, test)
    if sorted(fit + val) != outer["fit"] or (not val and done["probe"] != test):
        raise DataError("Unexpected outer membership")
    if done["config"]["model"].get("standardize_features") and done.get("feature_fit_ids") != fit:
        raise DataError("MRI feature fit IDs disagree with training membership")
    tr = done["config"]["training"]
    if tr.get("fixed_epochs"):
        valid_epochs = CHECKPOINTS if tr.get("regularized") and not val else (tr["max_epochs"],)
        if done["selected"] not in valid_epochs or done["epochs"] != tr["max_epochs"]:
            raise DataError("Fixed training budget incomplete")
        if tr.get("regularized") and val:
            trace = done.get("validation_trace", {})
            if (
                set(trace) != {str(epoch) for epoch in CHECKPOINTS}
                or object_hash(trace) != done.get("trace_hash")
                or not np.allclose(trace[str(tr["max_epochs"])], done["p"], atol=1e-6, rtol=0)
            ):
                raise DataError("Invalid validation trace")
    for filename, key in [("history.csv", "history_hash"), ("pathways.npz", "pathways_hash")]:
        if key in done and file_hash(run / filename) != done[key]:
            raise DataError(f"Changed {filename} in {run}")
    if file_hash(run / "best.pt") != done["checkpoint_hash"]:
        raise DataError("Changed checkpoint")
    bank = read_json(run / "targets.json")
    genes = bank["rna_fit_ids"]
    assert_disjoint(genes, val, test)
    if not set(genes) <= allowed_rna or bank["mri_fit_ids"] != fit:
        raise DataError("Invalid bank")
    if bank["transform"]["fit_ids"] != genes or bank["residual"]["fit_ids"] != genes:
        raise DataError("RNA transforms mismatch")
    anchors = set(bank["anchor_ids"])
    if anchors != set(fit) & set(genes):
        raise DataError("Unverified training anchor")
    cuts = bank.get("reliability", {}).get("inner_folds", [])
    held = []
    for c in cuts:
        held.extend(c["heldout_ids"])
        assert_disjoint(c["heldout_ids"], c["train_anchor_ids"])
        if set(c["train_anchor_ids"]) != anchors - set(c["heldout_ids"]) or set(
            c["transform_fit_ids"]
        ) != set(genes) - set(c["heldout_ids"]):
            raise DataError("Invalid cross-fitting partition")
        if any(not set(ids) <= set(c["train_anchor_ids"]) for ids in c["pathway_fit_ids"]):
            raise DataError("Held-out patient in Ridge")
        permutation = bank["shuffle_permutation"]
        source = {genes[permutation[genes.index(pid)]] for pid in c["heldout_ids"]}
        if source != set(c["heldout_ids"]):
            raise DataError("Shuffle crossed cross-fit boundary")
    if cuts and sorted(held) != sorted(anchors):
        raise DataError("Cross-fit coverage mismatch")
    teachers = []
    if done["method"] == "generic_paired_kd":
        teachers = read_json(run / "teacher.json")
        for c in teachers:
            assert_disjoint(c["train_ids"], c["heldout_ids"])
            if (
                done["config"]["model"].get("standardize_features")
                and c.get("feature_fit_ids") != c["train_ids"]
            ):
                raise DataError("Invalid KD MRI normalization partition")
            if c["train_ids"] != c["transform_fit_ids"] or set(c["train_ids"] + c["heldout_ids"]) != anchors:
                raise DataError("Invalid KD teacher")
    with np.load(run / "targets.npz") as z:
        if not np.isfinite(z["targets"]).all() or (z["weights"] < 0).any():
            raise DataError("Invalid bank values")
        if z["weights"].any() and not np.isclose(z["weights"].sum(), 1):
            raise DataError("Utility weights not normalized")
    return dict(
        method=done["method"],
        run=str(run),
        role="validation" if val else "refit",
        n=len(fit),
        anchors=len(anchors),
        active=done["active"],
        moved=bank["moved"],
        ridge_folds=len(cuts),
        teacher_folds=len(teachers),
        supported=sum(x.get("supported", 0) for x in bank["transport"].values()),
        epochs=done["epochs"],
        checkpoint_epoch=done["selected"],
        seconds=done["seconds"],
        peak_vram=done["peak_vram"],
    )


def check_branch_plan(study, run, fit):
    bank = read_json(run / "targets.json")
    genes = bank["rna_fit_ids"]
    if genes != sorted((set(fit) | set(study.plan["genes"])) & study.rna.keys()):
        raise DataError("Unexpected RNA membership for branch weighting")
    expected = branch_plan(fit, study.y(fit), genes, study.y(genes))
    if bank.get("branch_plan") != expected:
        raise DataError("Fit-only branch plan mismatch")
    return {
        f"{name}_{field}": value
        for name, plan in expected.items()
        for field, value in (
            ("n0", plan["counts"][0]),
            ("n1", plan["counts"][1]),
            ("weight0", plan["weights"][0]),
            ("weight1", plan["weights"][1]),
            ("coefficient", plan["coefficient"]),
        )
    }


def inspect_jobs(study, out, methods=None):
    root = directory(study)
    jobs = []
    for f in study.plan["folds"]:
        folder = root / f"{f['seed']}_{f['fold']}"
        for path in sorted(folder.glob("*/*/*/complete.json")) + sorted(folder.glob("*/refit/complete.json")):
            method = path.relative_to(folder).parts[0]
            if methods is not None and method not in methods:
                continue
            row = verify_job(path.parent, f, set(study.rna))
            if row["method"] != method:
                raise DataError("Job method differs from its directory")
            if study.cfg.training.balance_branches and method not in {
                "mri_only",
                "label_smoothing",
                "generic_paired_kd",
            }:
                row.update(check_branch_plan(study, path.parent, read_json(path)["fit"]))
            jobs.append(row)
    sensitivity = []
    for f in study.plan["folds"]:
        for folder in (root / "sensitivity").glob(f"*/*/{f['seed']}_{f['fold']}"):
            for path in sorted(folder.glob("*/*/complete.json")) + sorted(folder.glob("refit/complete.json")):
                sensitivity.append(verify_job(path.parent, f, set(study.rna)))
    if sensitivity:
        csv(out / "sensitivity_audit.csv", sensitivity)
    if jobs:
        csv(out / "fit_audit.csv", jobs)
    result = dict(
        protocol=study.fingerprint,
        verified_jobs=len(jobs),
        verified_sensitivity_jobs=len(sensitivity),
        by_method=Counter(r["method"] for r in jobs),
        ridge_folds=sum(r["ridge_folds"] for r in jobs),
        teacher_folds=sum(r["teacher_folds"] for r in jobs),
    )
    write_json(out / "job_integrity.json", result)
    return result
