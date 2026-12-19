"""Fixed-budget comparators on the same outer training patients as PACT."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pact_gbm.models.fusion_baselines import AdaptedMMMoE
from pact_gbm.exceptions import DataError
from .model import Projection, predict_primary, STRENGTH
from .routing import ROUTES, PARAMS, coupling, routing_loss
from .kernel import fit as fit_kernel

CLASSICAL = ("logistic", "svm_rbf", "forest")
FUSION = ("ef", "lf", "moe", "mkd")
GUIDED = (*FUSION, "paired_kd", "rank_transfer", "regression")
BASELINES = (*CLASSICAL, *GUIDED)


def normalize(x):
    mean = x.mean(0)
    scale = x.std(0).clip(min=1e-6)
    return np.clip((x - mean) / scale, -4, 4), dict(center=mean, scale=scale)


def rna_input(raw, state=None):
    valid = np.isfinite(raw)
    if state is None:
        count = valid.sum(0).clip(min=1)
        mean = np.where(valid, raw, 0).sum(0) / count
        scale = np.sqrt(np.where(valid, (raw - mean) ** 2, 0).sum(0) / count).clip(min=1e-6)
        state = dict(rna_mean=mean, rna_scale=scale)
    values = np.where(valid, (raw - state["rna_mean"]) / state["rna_scale"], 0)
    return np.column_stack([values, valid]), state


def reference_margins(z, y, rows):
    """Adapted Rank Transfer, Sharmanska et al. ICCV 2013, Algorithm 1.

    Learn the RNA ranking on measured training pairs. Opposite signed copies
    with half penalty enforce the bias-free pairwise hinge objective.
    """
    pos, neg = (np.flatnonzero(y == c) for c in (1, 0))
    if not len(pos) or not len(neg):
        raise DataError("Rank Transfer requires training pairs from both classes")
    features, _ = rna_input(z)
    diffs = (features[pos, None, :] - features[None, neg, :]).reshape(len(pos) * len(neg), -1)
    signs = np.ones(len(diffs))
    teacher_model = SVC(kernel="linear", C=0.5, tol=1e-6)
    teacher_model.fit(np.vstack([diffs, -diffs]), np.r_[signs, -signs])
    scores = features @ teacher_model.coef_[0]
    rho = scores[pos, None] - scores[None, neg]
    keep = rho > 0.1
    audit = dict(
        teacher_margin=rho,
        retained_pairs=int(keep.sum()),
        margin_cutoff=0.1,
        positive=rows[pos],
        negative=rows[neg],
    )
    if not keep.any():
        audit["fallback"] = "No RNA margins above 0.1"
        return None, audit
    return (rows[pos], rows[neg], keep / keep.sum(), np.where(keep, rho, 0)), audit


def teacher(x, z, y, ids, seed):
    if np.bincount(y, minlength=2).min() < 3:
        raise DataError("OOF teacher requires three paired patients per class")
    scores = np.zeros(len(x))
    cuts = []
    for train, test in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y):
        a, state = rna_input(z[train])
        b, _ = rna_input(z[test], state)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(np.c_[x[train], a], y[train])
        scores[test] = model.decision_function(np.c_[x[test], b])
        cuts.append(dict(fit=[ids[i] for i in train], held=[ids[i] for i in test]))
    return torch.tensor(scores), cuts


class Fusion(nn.Module):
    def __init__(self, width, pathways, name):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 12))
        self.gene = nn.Sequential(nn.Linear(2 * pathways, 32), nn.Tanh(), nn.Linear(32, 12))
        self.fuse = AdaptedMMMoE(dropout=0.0, kind="moe" if name == "mkd" else name)

    def forward(self, x=None, z=None):
        return self.fuse(
            self.image(x) if x is not None else None, self.gene(z) if z is not None else None
        ).logits


def fit_baseline(
    raw, y, ids, *, bank, seed, variant, epochs, validation=None, mass=0.75, max_edges=1_000_000
):
    x, state = normalize(raw)
    meta = dict(fit=ids, seed=seed, variant=variant, active=False, history=[])
    if variant in CLASSICAL:
        if variant == "logistic":
            clf = LogisticRegression(max_iter=2000).fit(x, y)
            state.update(coef=clf.coef_[0], bias=clf.intercept_[0])
        elif variant == "svm_rbf":
            clf = SVC(kernel="rbf", probability=True, random_state=seed).fit(x, y)
            state.update(
                sv=clf.support_vectors_,
                dual=clf.dual_coef_[0],
                gamma=clf._gamma,
                bias=clf.intercept_[0],
                a=clf.probA_[0],
                b=clf.probB_[0],
            )
        else:
            clf = RandomForestClassifier(n_estimators=128, random_state=seed, n_jobs=1).fit(x, y)
            nodes = []
            for estimator in clf.estimators_:
                tree = estimator.tree_
                v = tree.value[:, 0, :]
                nodes.append(
                    np.c_[
                        tree.children_left,
                        tree.children_right,
                        tree.feature,
                        tree.threshold,
                        v[:, 1] / v.sum(1),
                    ]
                )
            state.update(nodes=np.vstack(nodes), lengths=np.array(list(map(len, nodes))))
        if variant != "svm_rbf":
            np.testing.assert_allclose(predict(variant, raw, state), clf.predict_proba(x)[:, 1], atol=1e-10)
        else:
            np.testing.assert_allclose(svm_score(x, state), clf.decision_function(x), atol=1e-8)
        return state, meta

    keys, z, labels = bank
    idx = {k: i for i, k in enumerate(ids)}
    paired = [i for i, k in enumerate(keys) if k in idx]
    rows = np.array([idx[keys[i]] for i in paired], dtype=int)
    if (not len(rows) and variant != "moe") or not np.array_equal(y[rows], labels[paired]):
        raise DataError("Unaligned multimodal baseline")
    if variant == "rank_transfer":
        edges, diagnostic = reference_margins(z[paired], y[rows], rows)
        meta.update(bank=[keys[i] for i in paired], **diagnostic)
        return fit_kernel(raw, y, ids, edges, seed, STRENGTH, epochs, meta)
    routing = variant in ROUTES
    if routing:
        if variant == "route_shuffle":
            perm = np.arange(len(z))
            rng = np.random.default_rng(seed + 431)
            for c in (0, 1):
                ix = rng.permutation(np.flatnonzero(y[rows] == c))
                perm[ix] = np.roll(ix, 1)
            z = z[perm]
            meta["permutation"] = perm
        plan, details = coupling(raw, y, ids, (keys, z, labels), seed, variant, mass, max_edges)
        meta.update(details, routing_history=[])
        variant = "moe"
    genes, scaling = rna_input(z)
    meta["bank"] = keys
    if variant == "paired_kd":
        soft, meta["teacher_cuts"] = teacher(raw[rows], z[paired], y[rows], [keys[i] for i in paired], seed)
    x = torch.tensor(x, dtype=torch.float64)
    g = torch.tensor(genes, dtype=torch.float64)
    target = torch.tensor(y, dtype=torch.long)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if variant in FUSION:
            model = Fusion(x.shape[1], z.shape[1], variant).double()
        else:
            model = Projection(x.shape[1]).double()
            if variant == "regression":
                model.decoder = nn.Linear(32, z.shape[1]).double()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        if validation is not None:
            from sklearn.metrics import roc_auc_score

            vx, vy = validation
            vx = torch.tensor(np.clip((vx - state["center"]) / state["scale"], -4, 4), dtype=x.dtype)
            vy = torch.tensor(vy, dtype=torch.long)
            meta["validation"] = []
        for step in range(epochs):
            if variant in FUSION:
                vision = model(x=x)
                cls = F.cross_entropy(vision, target)
                terms = [cls]
                if len(keys):
                    gene = model(z=g)
                    terms.append(F.cross_entropy(gene, torch.tensor(labels, dtype=torch.long)))
                if len(rows):
                    joint = model(x[rows], g[paired])
                    terms.append(F.cross_entropy(joint, target[rows]))
                loss = torch.stack(terms).mean()
                if routing:
                    student = model.fuse.router_v(model.image(x)).float().softmax(1)
                    with torch.no_grad():
                        teacher_gate = model.fuse.router_g(model.gene(g)).float().softmax(1)
                    kl, bal = routing_loss(student, teacher_gate, plan, meta["variant"] != "route_no_balance")
                    if meta["active"]:
                        loss = loss + min(1, (step + 1) / PARAMS["ramp"]) * (
                            PARAMS["kl"] * kl + PARAMS["balance"] * bal
                        )
                    meta["routing_history"].append(
                        dict(
                            epoch=step + 1,
                            kl=kl.item(),
                            balance=bal.item(),
                            image_expert_1=student[:, 0].mean().item(),
                            rna_expert_1=teacher_gate[:, 0].mean().item(),
                        )
                    )
                if variant == "mkd":
                    # Online multimodal distillation only on observed pairs.
                    soft_joint = (joint.detach() / 2).softmax(1)
                    kd = [
                        4 * F.kl_div((v / 2).log_softmax(1), soft_joint, reduction="batchmean")
                        for v in (vision[rows], gene[paired])
                    ]
                    loss = loss + 0.25 * torch.stack(kd).mean()
            else:
                logits, h = model(x)
                cls = F.binary_cross_entropy_with_logits(logits, target.double())
                if variant == "paired_kd":
                    aux = 4 * F.binary_cross_entropy_with_logits(logits[rows] / 2, torch.sigmoid(soft / 2))
                else:
                    values, mask = g[paired].chunk(2, dim=1)
                    aux = ((model.decoder(h[rows]) - values).square() * mask).sum() / mask.sum().clamp_min(1)
                loss = cls + 0.25 * min(1, (step + 1) / 20) * aux
            if not torch.isfinite(loss):
                raise DataError("Invalid baseline loss")
            meta["history"].append([step + 1, cls.item(), None, None, loss.item()])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if validation is not None:
                with torch.no_grad():
                    tr, va = model(x=x), model(x=vx)
                    meta["validation"].append(
                        dict(
                            epoch=step + 1,
                            train_accuracy=(tr.argmax(1) == target).double().mean().item(),
                            validation_accuracy=(va.argmax(1) == vy).double().mean().item(),
                            train_loss=F.cross_entropy(tr, target).item(),
                            validation_loss=F.cross_entropy(va, vy).item(),
                            validation_auroc=roc_auc_score(vy.numpy(), va.softmax(1)[:, 1].numpy())
                            if len(vy.unique()) == 2
                            else None,
                        )
                    )

    if routing:
        state.update(
            {
                k: t.detach().numpy()
                for k, t in model.state_dict().items()
                if not k.startswith(("gene.", "fuse.router_g."))
            }
        )
        with torch.no_grad():
            expected = model(x=x).softmax(1)[:, 1].numpy()
        np.testing.assert_allclose(predict(meta["variant"], raw, state), expected, atol=1e-12, rtol=0)
    elif variant in FUSION:
        state.update(scaling)
        state.update({k: t.detach().numpy() for k, t in model.state_dict().items()})
    else:
        state.update(
            projection=model.project[0].weight.detach().numpy(),
            offset=model.project[0].bias.detach().numpy(),
            head=model.classifier.weight.detach().numpy()[0],
            bias=model.classifier.bias.item(),
        )
    return state, meta


def svm_score(x, s):
    from scipy.spatial.distance import cdist

    return np.exp(-s["gamma"] * cdist(x, s["sv"], "sqeuclidean")) @ s["dual"] + s["bias"]


def predict(name, raw, state, *, rna=None):
    """MRI inference by default. Explicit paired analysis only for fusion models."""
    from scipy.special import expit

    if name in ("pact_hybrid", "kernel_moe"):
        if rna is not None:
            raise DataError("Hybrid export accepts MRI only")
        kernel = predict_primary(raw, {k[7:]: state[k] for k in state if k.startswith("kernel_")})
        w = float(state["weight"])
        if not 0 <= w <= 1:
            raise DataError("Invalid mixture weight")
        if w == 0:
            return kernel
        expert = predict("pact_route", raw, {k[7:]: state[k] for k in state if k.startswith("expert_")})
        return (1 - w) * kernel + w * expert
    if name in ROUTES:
        if rna is not None:
            raise DataError("Routing export accepts MRI only")
        x = np.clip((raw - state["center"]) / state["scale"], -4, 4)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = Fusion(x.shape[1], 1, "moe").double().eval()
            del model.gene, model.fuse.router_g
            model.load_state_dict({k: torch.tensor(state[k]) for k in model.state_dict()})
            return model(x=torch.tensor(x, dtype=torch.float64)).softmax(1)[:, 1].numpy()
    if name not in (*CLASSICAL, *FUSION):
        return predict_primary(raw, state)
    x = np.clip((raw - state["center"]) / state["scale"], -4, 4)
    if name == "logistic":
        return expit(x @ state["coef"] + state["bias"])
    if name == "svm_rbf":
        return expit(-state["a"] * svm_score(x, state) + state["b"])
    if name == "forest":
        values = []
        x = x.astype(np.float32)
        for tree in np.split(state["nodes"], np.cumsum(state["lengths"])[:-1]):
            idx = np.zeros(len(x), dtype=int)
            while True:
                use = np.flatnonzero(tree[idx, 0] >= 0)
                if not len(use):
                    break
                nodes = tree[idx[use]]
                right = x[use, nodes[:, 2].astype(int)] > nodes[:, 3]
                idx[use] = nodes[np.arange(len(use)), right.astype(int)].astype(int)
            values.append(tree[idx, 4])
        return np.mean(values, axis=0)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = Fusion(x.shape[1], len(state["rna_mean"]), name).double().eval()
        model.load_state_dict({k: torch.tensor(state[k]) for k in model.state_dict()})
        g = None if rna is None else torch.tensor(rna_input(rna, state)[0], dtype=torch.float64)
        return model(torch.tensor(x, dtype=torch.float64), g).softmax(1)[:, 1].numpy()
