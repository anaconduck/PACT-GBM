"""Repeated nested development evaluation. No external outcomes or reference scores."""

import ast
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.special import softmax

from pact_gbm.data.manifests import read_manifest
from pact_gbm.data.datasets import load_features
from pact_gbm.data.feature_cache import choose_device
from pact_gbm.data.splits import assert_disjoint
from pact_gbm.data.research_audit import csv
from pact_gbm.exceptions import DataError, UnavailableError
from pact_gbm.models.registry import build_model
from pact_gbm.models.spatial import patient_descriptors, SPATIAL_SETS
from pact_gbm.training.engine import predict, train_one_epoch
from pact_gbm.training.branch_weights import branch_plan
from pact_gbm.training.operating_point import CHECKPOINTS, calibrate
from pact_gbm.training.distillation import teacher_oof
from pact_gbm.training.checkpoints import rng_state, restore_rng
from pact_gbm.training.runtime import parameter_counts
from pact_gbm.transfer.target_bank import build_targets
from pact_gbm.transfer.anchor_regressor import AnchorRegressor
from pact_gbm.utils.io import write_json, read_json, save_torch, save_npz
from pact_gbm.utils.hashing import file_hash, object_hash, array_hash
from pact_gbm.utils.reproducibility import seed_everything, environment_report

MAIN = ["mri_only", "adapted_mm_moe", "generic_paired_kd", "pact_gbm"]
ABL = [
    "no_class_residual",
    "no_reliability",
    "no_unpaired_transfer",
    "no_true_pair_supervision",
    "class_prototype",
    "within_class_gene_shuffle",
    "random_targets",
    "label_smoothing",
]
ALIASES = {"mm_moe": MAIN[1], "paired_kd": MAIN[2]}


def guard(cfg):
    gate = read_json(cfg.path("reports/audit/gate.json"))
    if (
        cfg.synthetic
        or gate["development"] not in ("PASS", "PASS_WITH_WARNINGS")
        or gate["config"] != object_hash(cfg.as_dict()["data"])
    ):
        raise DataError("Development blocked. Re-run audit --all with current configuration")
    return gate


def partition(ids, records, k, seed):
    for key in ["subtype_pair", "binary_pair", "binary"]:
        strata = [
            str(records[p]["subtype"] if key.startswith("subtype") else records[p]["label"])
            + (str(bool(records[p]["rna_sample_id"])) if key.endswith("pair") else "")
            for p in ids
        ]
        if min(Counter(strata).values()) >= k:
            break
    else:
        raise DataError("Insufficient patients in a class")
    for i, (a, b) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(ids, strata)):
        fit, test = sorted(ids[j] for j in a), sorted(ids[j] for j in b)
        assert_disjoint(fit, test)
        yield dict(fold=i, fit=fit, test=test, strata=key)


def split_plan(cfg, save=True):
    gate = guard(cfg)
    records = {
        r["patient_id"]: r
        for r in read_manifest(cfg.derived / "manifests/patients.json")
        if r["eligibility_status"] == "eligible_pending_qc"
    }
    e = cfg.experiments
    ids = sorted(
        p
        for p, r in records.items()
        if not r["is_external"] and r["qc_status"] == "passed" and r["sequences"]
    )
    if len(ids) != gate["counts"][0]["total"]:
        raise DataError("Incomplete MRI preparation or unresolved QC exclusions")
    genes = sorted(
        p for p, r in records.items() if not r["is_external"] and not r["sequences"] and r["rna_sample_id"]
    )
    external = sorted(p for p, r in records.items() if r["is_external"])
    assert_disjoint(ids, genes, external)
    folds = []
    for seed in e.split_seeds:
        for fold in partition(ids, records, e.folds, seed):
            fold.update(
                seed=seed, inner=list(partition(fold["fit"], records, e.inner_folds, seed + fold["fold"]))
            )
            folds.append(fold)
    plan = dict(ids=ids, genes=genes, folds=folds)
    plan["hash"] = object_hash(plan)
    if save:
        write_json(cfg.derived / "splits/nested.json", plan)
    return plan


def youden(y, p):
    f, t, h = roc_curve(y, p, drop_intermediate=False)
    j = t - f
    valid = np.isfinite(h)
    return float(max(h[valid & np.isclose(j, j[valid].max(), atol=1e-12, rtol=0)]))


def evaluate(model, x, y, device):
    logits = predict(model, x, device)
    prob = softmax(logits.astype(float), axis=1)[:, 1]
    return prob, dict(
        loss=float(np.mean(np.logaddexp(0, (logits[:, 1] - logits[:, 0]) * (1 - 2 * y)))),
        accuracy=float(((prob >= 0.5) == y).mean()),
        auroc=float(roc_auc_score(y, prob)),
    )


def head(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("mri.backbone.")}


def restore(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({**model.state_dict(), **state}, strict=True)
    model.eval()


class Study:
    def __init__(self, cfg, preflight=False, *, internal=False, report_only=False):
        self.cfg = cfg
        self.root = cfg.path(cfg.output)
        # Internal studies never replace the v2 split manifest or share run directories.
        self.plan = split_plan(cfg, False) if internal else read_json(cfg.derived / "splits/nested.json")
        if not internal and self.plan != split_plan(cfg, False):
            raise DataError("Stale split or unexpected patient membership")
        if preflight:
            from copy import deepcopy

            self.cfg = cfg = deepcopy(cfg)
            cfg.experiments.split_seeds = cfg.experiments.split_seeds[:1]
            cfg.experiments.budget = 1
            self.plan = split_plan(cfg, False)
            self.root = self.root / "preflight"
        self.records = {r["patient_id"]: r for r in read_manifest(cfg.derived / "manifests/patients.json")}
        ids = self.plan["ids"]
        self.features = dict(
            zip(
                ids,
                load_features(
                    self.records, ids, cfg.model.weights_sha256, object_hash(cfg.as_dict()["preprocessing"])
                ),
            )
        )
        self.extra_features = {}
        if cfg.experiments.compare_mri_features:
            if not internal:
                raise DataError("Multiscale comparison requires the internal command")
            if cfg.experiments.spatial_features:
                from pact_gbm.data.spatial import load_spatial

                self.extra_features = load_spatial(cfg, self.records, ids)
            else:
                from pact_gbm.data.multiscale import load_multiscale

                self.extra_features = load_multiscale(cfg, self.records, ids)
        self.device = choose_device(cfg)
        path = cfg.derived / "expression/pathways.npz"
        meta = read_json(path.with_suffix(".json"))
        if (
            meta["config_hash"] != object_hash(cfg.as_dict()["data"])
            or file_hash(path) != meta["pathways_hash"]
            or meta["score"] != "mean_expression"
        ):
            raise DataError("Stale RNA cache")
        with np.load(path) as data:
            self.rna = dict(zip(data["ids"].tolist(), zip(data["scores"], data["mask"])))
            self.names = data["names"].tolist()
            allowed = {i for i in ids + self.plan["genes"] if self.records[i]["rna_sample_id"]}
            if set(self.rna) != allowed or not np.array_equal(self.y(data["ids"]), data["labels"]):
                raise DataError("RNA identity or label mismatch")
        self.env = environment_report()
        root = Path(__file__).resolve().parents[1]
        self.code = object_hash(
            {
                str(p.relative_to(root)): object_hash(ast.dump(ast.parse(p.read_text())))
                for name in ["models", "transfer", "losses", "training", "data"]
                for p in (root / name).glob("*.py")
                if p.stem not in {"locking", "research_audit"}
            }
        )
        for name, expected in guard(cfg)["source_hashes"].items():
            if file_hash(Path(name)) != expected:
                raise DataError("Raw input changed. Re-run audit and preparation.")
        self.fingerprint = object_hash(
            [
                self.plan["hash"],
                self.code,
                self.env,
                cfg.as_dict(),
                array_hash(self.x(ids)),
                {pid: array_hash(x) for pid, x in self.extra_features.items()},
                self.y(ids),
                self.rna,
            ]
        )

        if internal:
            self.root = self.root / f"budget_{cfg.experiments.budget}"
            plan_path = self.root / "development" / self.fingerprint[:16] / "nested.json"
            if plan_path.exists() and read_json(plan_path) != self.plan:
                raise DataError("Inconsistent internal split manifest")
            if not plan_path.exists():
                if report_only:
                    raise DataError(
                        "No matching internal split. Check seed, budget, environment and training code."
                    )
                write_json(plan_path, self.plan)

    def x(self, ids, cfg=None):
        if cfg is None or cfg.model.feature_set == "final":
            return np.stack([self.features[i] for i in ids])
        return np.stack([self.extra_features[i][:, : cfg.model.feature_width] for i in ids])

    def y(self, ids):
        return np.array([self.records[i]["label"] for i in ids], dtype=np.int64)

    def raw(self, ids):
        if not ids:
            return np.empty((0, 50)), np.empty((0, 50), bool)
        return tuple(map(np.stack, zip(*(self.rna[i] for i in ids))))

    def fit(self, cfg, method, seed, fit, val, run, epochs=None, probe=(), threshold=None, calibration=None):
        assert_disjoint(fit, val, list(probe), self.plan["genes"])
        if not set(fit + val + list(probe)) <= set(self.plan["ids"]) or bool(val) == bool(epochs):
            raise DataError("Expected either inner validation or fixed length refit")
        x, y = self.x(fit, cfg), self.y(fit)
        genes = (
            sorted((set(fit) | set(self.plan["genes"])) & self.rna.keys())
            if method not in ("mri_only", "label_smoothing")
            else []
        )
        raw, mask = self.raw(genes)
        key = object_hash(
            [
                self.code,
                self.env,
                cfg.as_dict(),
                method,
                seed,
                fit,
                val,
                epochs,
                probe,
                threshold,
                calibration,
                array_hash(x),
                y,
                genes,
                self.y(genes),
                array_hash(raw),
                array_hash(mask),
                array_hash(self.x(val or probe, cfg)) if val or probe else None,
                self.y(val),
            ]
        )
        done = run / "complete.json"
        best, last = run / "best.pt", run / "last.pt"
        if done.exists():
            result = read_json(done)
            if result["key"] != key or result["checkpoint_hash"] != file_hash(best):
                raise DataError(f"Stale result {run}. Use a fresh output directory")
            return result
        if cfg.training.regularized:
            if val and calibration is not None:
                raise DataError("Cannot calibrate inner predictions")
            if not val and (epochs not in CHECKPOINTS or threshold != 0.5 or calibration is None):
                raise DataError("Refit needs an inner-selected checkpoint and calibration")
        elif cfg.training.fixed_epochs and epochs is not None and epochs != cfg.training.max_epochs:
            raise DataError("Fixed-epoch refit must use the entire training schedule")
        t = time.perf_counter()
        device = self.device
        seed_everything(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        bank = build_targets(cfg, method, seed, fit, y, x, genes, self.y(genes), raw, mask)
        genes = bank.metadata["rna_fit_ids"]
        if method == "within_class_gene_shuffle" and not bank.metadata["moved"]:
            raise UnavailableError("No movable anchor within cross-fit strata")
        if bank.metadata.get("unavailable_reason"):
            raise UnavailableError(bank.metadata["unavailable_reason"])
        if cfg.training.balance_branches and method not in {
            "mri_only",
            "label_smoothing",
            "generic_paired_kd",
        }:
            bank.metadata["branch_plan"] = branch_plan(fit, y, genes, self.y(genes))
        write_json(run / "targets.json", bank.metadata)
        save_npz(
            run / "targets.npz",
            targets=bank.targets,
            mask=bank.mask,
            confidence=bank.confidence,
            paired=bank.paired,
            weights=bank.weights,
        )
        kd = (None, None)
        if method == "generic_paired_kd":
            logits, valid, trace = teacher_oof(cfg, seed, x, fit, y, genes, *self.raw(genes), device)
            write_json(run / "teacher.json", trace)
            save_npz(run / "teacher.npz", logits=logits, valid=valid)
            kd = logits, valid
        model = build_model(cfg, method).to(device)
        model.mri.fit_features(torch.from_numpy(x))
        tr = cfg.training
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=tr.lr, weight_decay=tr.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tr.max_epochs)
        history = []
        score = -1.0
        selected = 0
        best_state = {}
        validation_trace = {}
        if last.exists():
            state = torch.load(last, map_location="cpu", weights_only=False)
            if state["key"] != key:
                raise DataError("Incompatible checkpoint")
            model.load_state_dict(state["head"], strict=False)
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            restore_rng(state["rng"])
            history, selected, score = state["history"], state["selected"], state["score"]
            best_state = state["best"]
            validation_trace = state.get("validation_trace", {})
            if best_state:
                save_torch(best, best_state)
        valid_x, valid_y = (self.x(val, cfg), self.y(val)) if val else (None, None)
        gene_labels = self.y(genes)
        budget = tr.max_epochs if tr.fixed_epochs else (epochs or tr.max_epochs)
        for epoch in range(len(history), budget):
            if val and not tr.fixed_epochs and epoch - selected >= tr.patience:
                break
            start = time.perf_counter()
            stats = train_one_epoch(
                model, opt, cfg, seed, epoch, fit, y, x, genes, gene_labels, bank, device, *kd
            )
            _, train = evaluate(model, x, y, device)
            valid_p, valid = evaluate(model, valid_x, valid_y, device) if val else (None, {})
            if tr.regularized and val and epoch + 1 in CHECKPOINTS:
                validation_trace[str(epoch + 1)] = valid_p.tolist()
            checkpoint_due = not tr.fixed_epochs or (epoch + 1) % 10 == 0 or epoch + 1 == tr.max_epochs
            # Inner runs keep the final model plus candidate predictions. Refit keeps the
            # exact epoch chosen across all inner folds, without evaluating probe by epoch.
            if tr.regularized and not val:
                if epoch + 1 == epochs:
                    selected = epochs
                    best_state = {name: value.clone() for name, value in head(model).items()}
            elif tr.fixed_epochs or not val or valid["auroc"] > score:
                selected, score = epoch + 1, valid.get("auroc", -1)
                if checkpoint_due:
                    best_state = {name: value.clone() for name, value in head(model).items()}
                if not tr.fixed_epochs or epoch + 1 == tr.max_epochs:
                    save_torch(best, best_state)
            history.append(
                dict(
                    epoch=epoch + 1,
                    **stats,
                    **{"train_" + k: v for k, v in train.items()},
                    **{"validation_" + k: v for k, v in valid.items()},
                    learning_rate=opt.param_groups[0]["lr"],
                    classification_loss=sum(stats[k] or 0 for k in ["ce_mri", "ce_gene", "ce_joint"]),
                    paired_loss=stats["pair"],
                    unpaired_loss=stats["unpaired"],
                    gradient_norm=stats["grad_norm"],
                    peak_vram=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                    epoch_time=time.perf_counter() - start,
                )
            )
            scheduler.step()
            if tr.fixed_epochs and (epoch + 1) % 25 == 0:
                print(
                    f"{method} {run.parent.name}/{run.name} epoch {epoch + 1}/{tr.max_epochs} train_loss={train['loss']:.4f}",
                    flush=True,
                )
            # A fixed run checkpoints every ten epochs. On interruption replay at most nine.
            if not checkpoint_due:
                continue
            save_torch(
                last,
                dict(
                    key=key,
                    head=best_state if tr.fixed_epochs and (val or not tr.regularized) else head(model),
                    validation_trace=validation_trace,
                    optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(),
                    history=history,
                    selected=selected,
                    score=score,
                    rng=rng_state(),
                    best=best_state,
                ),
            )
        if tr.regularized and not val:
            if not best_state or selected != epochs:
                raise DataError("Inner-selected checkpoint missing from refit")
            save_torch(best, best_state)
        restore(model, best)
        csv(run / "history.csv", history)
        ids = val or list(probe)
        p = (
            softmax(predict(model, self.x(ids, cfg), device).astype(float), axis=1)[:, 1]
            if ids
            else np.array([])
        )
        extra = {}
        if tr.regularized:
            if val:
                extra = dict(validation_trace=validation_trace, trace_hash=object_hash(validation_trace))
            else:
                extra = dict(raw_p=p.tolist(), calibration=calibration)
                p = calibrate(p, calibration)
        result = dict(
            **extra,
            key=key,
            method=method,
            seed=seed,
            fit=fit,
            val=val,
            probe=probe,
            selected=selected,
            epochs=len(history),
            history_hash=file_hash(run / "history.csv"),
            feature_fit_ids=fit if cfg.model.standardize_features else [],
            checkpoint_hash=file_hash(best),
            config_hash=object_hash(cfg.as_dict()),
            config=cfg.as_dict(),
            threshold=threshold,
            p=p.tolist(),
            anchors=int(bank.paired.sum()),
            active=int((bank.weights > 0).sum()),
            environment=self.env,
            **parameter_counts(model),
            peak_vram=history[-1]["peak_vram"],
            seconds=time.perf_counter() - t,
            run=str(run),
        )
        if method == "pact_gbm" and probe:
            self.pathways(model, cfg, bank, probe, fit, x, y, run)
            if (run / "pathways.npz").exists():
                result["pathways_hash"] = file_hash(run / "pathways.npz")
        write_json(done, result)
        return result

    def pathways(self, model, cfg, bank, probe, fit, x, y, run):
        pairs = [i for i in probe if i in self.rna]
        if not pairs:
            return
        xx = self.x(pairs, cfg)
        with torch.no_grad():
            pred = (
                model.forward_train({"features": torch.tensor(xx, device=self.device)})["aux"].cpu().numpy()
            )
        ix = bank.paired
        targets, mask = bank.residual.transform(
            bank.scores, self.y(bank.metadata["rna_fit_ids"]), bank.score_mask
        )
        rows = [bank.metadata["rna_fit_ids"].index(i) for i in np.asarray(fit)[ix]]
        spatial = cfg.model.feature_set in SPATIAL_SETS
        a = AnchorRegressor(cfg.experiments.ridge_alpha).fit(
            patient_descriptors(cfg, x[ix]) if spatial else x[ix].mean(1),
            targets[rows],
            mask[rows],
            list(np.array(fit)[ix]),
        )
        ridge, rm = a.predict(patient_descriptors(cfg, xx) if spatial else xx.mean(1))
        ref, valid = bank.residual.transform(*self._reference(bank, pairs))
        save_npz(
            run / "pathways.npz",
            ids=pairs,
            names=self.names,
            y=self.y(pairs),
            ref=ref * bank.transform.std,
            pact=pred * bank.transform.std,
            ridge=ridge * bank.transform.std,
            valid=valid,
            ridge_valid=rm,
            weights=bank.weights,
            utility=bank.metadata["reliability"]["raw_utility"],
        )

    def _reference(self, bank, pairs):
        scores, mask = bank.transform.transform(*self.raw(pairs))
        return scores, self.y(pairs), mask

    def pilot(self, seed, fold):
        outer = next(f for f in self.plan["folds"] if f["seed"] == seed and f["fold"] == fold)
        inner = outer["inner"][0]
        rows = []
        for method in MAIN:
            run = self.root / "pilot" / f"{seed}_{fold}" / self.code[:12] / method
            result = self.fit(self.cfg, method, seed, inner["fit"], inner["test"], run)
            row = {
                k: result[k]
                for k in [
                    "method",
                    "selected",
                    "epochs",
                    "trainable",
                    "seconds",
                    "peak_vram",
                    "anchors",
                    "active",
                ]
            }
            row.update(
                validation_n=len(inner["test"]),
                validation_auroc=roc_auc_score(self.y(inner["test"]), result["p"]),
            )
            rows.append(row)
            print(row, flush=True)
        csv(self.cfg.path("results/tables/computational_efficiency.csv"), rows)
        return rows
