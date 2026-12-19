"""Internal nested evaluation. One frozen prediction per outer patient and seed."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.special import expit

from pact_gbm.data.research_audit import csv
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.evaluation.manuscript import align
from pact_gbm.exceptions import DataError
from pact_gbm.paired_rank.features import read_patient, design
from pact_gbm.paired_rank.model import MAIN, STRENGTHS, VARIANTS, train_cut
from pact_gbm.utils.hashing import file_hash, implementation_hash, object_hash, array_hash
from pact_gbm.utils.io import read_json, save_npz, write_json


def select(y, predictions):
    y = np.asarray(y)
    scores = []
    for strength, p in zip(STRENGTHS, predictions, strict=True):
        if p.shape != y.shape or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise DataError("Invalid inner prediction vector")
        scores.append(
            dict(
                strength=strength,
                brier=np.mean((y - p) ** 2),
                accuracy=np.mean((p >= 0.5) == y),
                auroc=roc_auc_score(y, p),
            )
        )
    best = min(scores, key=lambda s: (s["brier"], -s["auroc"], s["strength"]))
    for row in scores:
        row["selected"] = row is best
    return best["strength"], scores


def fold_fit(study, f, features, folder):
    fit, test = f["fit"], f["test"]
    assert_disjoint(fit, test, study.plan["genes"])
    if sorted(fit + test) != sorted(study.plan["ids"]):
        raise DataError("Incomplete outer partition")
    order = [p for c in f["inner"] for p in c["test"]]
    if sorted(order) != sorted(fit) or len(f["inner"]) != study.cfg.experiments.inner_folds:
        raise DataError("Incomplete or repeated inner validation patients")
    val = {v: [] for v in VARIANTS}
    traces = []
    grid = {v: STRENGTHS if v != "mri_only" else (0.0,) for v in VARIANTS}
    for j, cut in enumerate(f["inner"]):
        assert_disjoint(cut["fit"], cut["test"], test)
        if sorted(cut["fit"] + cut["test"]) != sorted(fit):
            raise DataError("Inner fit must use only outer training patients")
        trace = {}
        pred, audits, _, _ = train_cut(study, cut["fit"], cut["test"], features, f["seed"], grid, trace=trace)
        traces.append(trace)
        for v in VARIANTS:
            val[v].append(pred[v])
        write_json(
            folder / f"inner_{j}.json", dict(outer_test=test, partition=cut, models=audits, predictions=pred)
        )
    y = study.y(order)
    selection = []
    chosen = {"mri_only": (0.0,)}
    for v in VARIANTS:
        if v != "mri_only":
            c, records = select(y, np.concatenate(val[v], axis=1))
            chosen[v] = (c,)
            selection.extend(dict(model=v, **item) for item in records)
    history = []
    for j, (trace, cut) in enumerate(zip(traces, f["inner"], strict=True)):
        for iteration, (a, b) in enumerate(trace[chosen[MAIN][0]], 1):
            for phase, logits, group in (("train", a, cut["fit"]), ("validation", b, cut["test"])):
                labels = study.y(group)
                history.append(
                    dict(
                        iteration=iteration,
                        inner=j,
                        phase=phase,
                        loss=np.mean(np.logaddexp(0, logits) - labels * logits),
                        accuracy=np.mean((logits >= 0) == labels),
                        auroc=roc_auc_score(labels, logits),
                    )
                )
    predictions, audits, models, params = train_cut(study, fit, test, features, f["seed"], chosen)
    write_json(folder / "refit.json", dict(partition=f, models=audits, selected=chosen, selection=selection))
    export = folder / "mri_only_inference.npz"
    save_npz(export, theta=models[MAIN][0], **params)
    with np.load(export, allow_pickle=False) as state:
        z, _ = design(np.stack([features[i] for i in test]), state)
        p = expit(z @ state["theta"][1:] + state["theta"][0])
        if not np.allclose(p, predictions[MAIN][0], rtol=0, atol=1e-12):
            raise DataError("Exported MRI predictions differ from fit")
    paths = [export, folder / "refit.json", *[folder / f"inner_{j}.json" for j in range(len(f["inner"]))]]
    return dict(
        predictions={v: predictions[v][0] for v in VARIANTS},
        selection=selection,
        history=history,
        hashes={p.name: file_hash(p) for p in paths},
    )


def run(study, resume=False):
    from pact_gbm.paired_rank.report import report

    cfg = study.cfg
    weights = cfg.path(cfg.model.weights)
    if not weights.is_file() or file_hash(weights) != cfg.model.weights_sha256:
        raise DataError("Local verified weights required")
    ids = study.plan["ids"]
    features = {}
    for count, i in enumerate(ids, 1):
        features[i] = read_patient(study, i)
        if count % 20 == 0 or count == len(ids):
            print(f"Deskriptor MRI {count}/{len(ids)}", flush=True)
    fingerprint = object_hash(
        [study.fingerprint, implementation_hash(), {i: array_hash(x) for i, x in features.items()}]
    )
    base = cfg.path("results/internal_paired_rank") / fingerprint[:16]
    rows, selection, pathways, refits, history = [], [], [], [], []
    for f in study.plan["folds"]:
        seed, k = f["seed"], f["fold"]
        folder = base / "folds" / f"{seed}_{k}"
        receipt = folder / "complete.json"
        key = object_hash([fingerprint, f])
        if resume and receipt.exists():
            done = read_json(receipt)
            if (
                done["key"] != key
                or object_hash(done["body"]) != done["checksum"]
                or any(file_hash(folder / name) != digest for name, digest in done["body"]["hashes"].items())
            ):
                raise DataError("Stale paired rank fold. Run without --resume to recompute.")
            result = done["body"]
        else:
            result = fold_fit(study, f, features, folder)
            write_json(receipt, dict(key=key, body=result, checksum=object_hash(result)))
        if set(result["predictions"]) != set(VARIANTS):
            raise DataError("Missing ablation")
        for variant, values in result["predictions"].items():
            for i, p in zip(f["test"], values, strict=True):
                rows.append(
                    dict(
                        model=variant,
                        patient_id=i,
                        seed=seed,
                        fold=k,
                        predicted_probability=p,
                        threshold=0.5,
                        predicted_label=int(p >= 0.5),
                        split_hash=study.plan["hash"],
                        protocol=fingerprint,
                    )
                )
        selection.extend(dict(seed=seed, fold=k, **r) for r in result["selection"])
        history.extend(dict(seed=seed, fold=k, **r) for r in result["history"])
        audit = read_json(folder / "refit.json")["models"][MAIN]
        refits.append(
            dict(
                seed=seed,
                fold=k,
                anchors=len(audit["anchor_ids"]),
                active=sum(w > 0 for w in audit["weights"]),
                **audit["transport"],
            )
        )
        for j, name in enumerate(study.names):
            pathways.append(
                dict(
                    seed=seed,
                    fold=k,
                    pathway=name,
                    weight=audit["weights"][j],
                    matching_gain=audit["matching_gain"][j],
                    agreement=np.mean(np.asarray(audit["signatures"])[:, j]),
                )
            )
        print(f"PACT rank | seed {seed} | fold {k} | {audit['transport']['status']}", flush=True)
    raw = pd.DataFrame(rows)
    raw["true_label"] = study.y(raw.patient_id)
    if not np.isfinite(raw.predicted_probability).all() or not raw.predicted_probability.between(0, 1).all():
        raise DataError("Invalid outer predictions")
    frames = {}
    for v in VARIANTS:
        g = raw[raw.model == v]
        frames[v] = align(g, ids, cfg.experiments.split_seeds, soft_vote=True)
        csv(base / "oof" / f"{v}.csv", g)
    out = base / "tables"
    csv(out / "selection.csv", selection)
    csv(out / "inner_history.csv", history)
    csv(out / "transport.csv", refits)
    csv(out / "pathway_by_fold.csv", pathways)
    p = pd.DataFrame(pathways)
    agg = p.groupby("pathway", as_index=False).agg(
        weight=("weight", "mean"),
        agreement=("agreement", "mean"),
        matching_gain=("matching_gain", "mean"),
        active_folds=("weight", lambda a: int((a > 0).sum())),
    )
    if len(agg) != 50:
        raise DataError("Expected 50 pathways")
    csv(out / "all_50_pathways.csv", agg)
    return report(study, base, frames, raw, fingerprint, refits)
