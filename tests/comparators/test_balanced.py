"""Synthetic tests of fit-local branch weights, partial reports and patient alignment."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch

from pact_gbm.evaluation.integrity import check_branch_plan
from pact_gbm.evaluation.internal import paired_changes
from pact_gbm.exceptions import DataError
from pact_gbm.runner import execute, parser
from pact_gbm.training.branch_weights import branch_plan, batch_factor
from pact_gbm.training.engine import train_one_epoch
from pact_gbm.utils.io import write_json


def test_balanced_workload():
    def dry(*args):
        return execute(parser().parse_args(["internal", "--dry-run", *args]))

    core = dry("--balanced", "--core")
    assert core["balance_branches"] and core["regularized"] and core["epochs"] == 200
    assert core["methods"] == ["adapted_mm_moe", "pact_gbm"] and core["fits"] == 350
    assert dry("--balanced")["fits"] == 2400
    assert dry("--balanced", "--core", "--report-only")["fits"] == 0
    assert not dry("--regularized")["balance_branches"]
    with pytest.raises(SystemExit):
        dry("--balanced", "--regularized")


def test_branch_class_mass_and_variable_batches():
    plan = branch_plan(list("abcde"), [0, 0, 1, 1, 1], list("cabfg"), [1, 0, 0, 0, 0])
    assert plan["mri"]["counts"] == [2, 3]
    assert plan["joint"]["counts"] == [2, 1]
    assert plan["gene"]["counts"] == [4, 1]
    for key, sizes in (("mri", [2, 2, 1]), ("gene", [2, 2, 1]), ("joint", [0, 2, 1])):
        item = plan[key]
        n = sum(sizes)
        np.testing.assert_allclose(np.multiply(item["counts"], item["weights"]), [n / 2, n / 2])
        assert np.mean([batch_factor(item, k, 3) for k in sizes]) == pytest.approx(item["coefficient"])
    with pytest.raises(DataError, match="Conflicting"):
        branch_plan(list("abc"), [0, 0, 1], list("ac"), [0, 0])
    with pytest.raises(DataError, match="joint"):
        branch_plan(list("abc"), [0, 0, 1], list("ad"), [0, 1])


def test_reject_heldout_or_tampered_weights(config):
    path = config.path("outputs/smoke/branch")
    fit = list("abcd")
    genes = list("ace")
    y = dict(zip("abcde", [0, 0, 1, 1, 0]))
    study = SimpleNamespace(
        plan={"genes": ["e"]}, rna=dict.fromkeys("acex"), y=lambda ids: np.array([y[i] for i in ids])
    )
    plan = branch_plan(fit, study.y(fit), genes, study.y(genes))
    bank = dict(rna_fit_ids=genes, branch_plan=plan)
    write_json(path / "targets.json", bank)
    assert check_branch_plan(study, path, fit)["joint_weight1"] == 1
    plan["joint"]["weights"][0] = 12
    write_json(path / "targets.json", bank)
    with pytest.raises(DataError, match="mismatch"):
        check_branch_plan(study, path, fit)
    bank["rna_fit_ids"] = [*genes, "x"]
    write_json(path / "targets.json", bank)
    with pytest.raises(DataError, match="membership"):
        check_branch_plan(study, path, fit)


def test_balanced_epoch_exact_loss_and_update_count(config):
    class Constant(torch.nn.Module):
        method = "adapted_mm_moe"

        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.tensor(0.0))
            self.gene_rows = []

        def forward_train(self, batch):
            n = len(next(iter(batch.values())))
            assert n <= 2
            if "features" not in batch:
                self.gene_rows.extend(batch["scores"][:, 0].tolist())
            return dict(logits=self.logit.expand(n, 2), aux=self.logit.expand(n, 50))

    tr = config.training
    tr.balance_branches, tr.mask_probability, tr.batch_size = True, 0.0, 2
    model = Constant()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    steps = []
    opt.register_step_post_hook(lambda *args: steps.append(True))
    bank = SimpleNamespace(
        targets=np.zeros((5, 50)),
        mask=np.zeros((5, 50), bool),
        weights=np.zeros(50),
        confidence=np.zeros(5),
        paired=np.array([1, 1, 1, 0, 0], bool),
        scores=np.repeat(np.arange(9)[:, None], 50, axis=1),
        score_mask=np.ones((9, 50), bool),
    )
    stats = train_one_epoch(
        model,
        opt,
        config,
        17,
        0,
        list("abcde"),
        np.array([0, 0, 1, 1, 1]),
        np.zeros((5, 16, 512), np.float32),
        list("abcfghijk"),
        np.array([0, 0, 1, 0, 0, 0, 0, 0, 1]),
        bank,
        torch.device("cpu"),
    )
    assert sorted(model.gene_rows) == list(range(9)) and len(steps) == 3
    assert stats["ce_mri"] == pytest.approx(np.log(2))
    assert stats["ce_gene"] == pytest.approx(0.5 * np.log(2))
    assert stats["ce_joint"] == pytest.approx(0.5 * np.log(2))
    assert stats["loss"] == pytest.approx(2 * np.log(2))


def test_paired_comparison_requires_same_patients_and_labels():
    old = pd.DataFrame(dict(y=[0, 0, 1, 1], decision=[0, 0, 0, 1]), index=list("abcd"))
    new = old.assign(decision=[1, 1, 1, 1]).iloc[::-1]
    diff = paired_changes(new, old)
    assert diff["corrected"] == 1 and diff["newly_wrong"] == 2
    assert diff["delta_accuracy_pp"] == -25 and diff["delta_fp"] == 2 and diff["delta_fn"] == -1
    with pytest.raises(DataError):
        paired_changes(new, old.iloc[:-1])
    with pytest.raises(DataError):
        paired_changes(new, old.assign(y=0))
