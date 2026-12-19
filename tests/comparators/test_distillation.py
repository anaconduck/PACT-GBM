import numpy as np
import torch

from pact_gbm.training.distillation import teacher_oof


def test_teacher_targets_are_oof(config):
    config.training.teacher_epochs = 1
    rng = np.random.default_rng(173)
    ids = [str(i) for i in range(18)]
    y = np.repeat([0, 1], 9)
    x = rng.normal(size=(18, 16, 512)).astype(np.float32)
    rna = rng.normal(size=(18, 50))
    logits, valid, folds = teacher_oof(config, 17, x, ids, y, ids, rna, np.ones_like(rna, bool), torch.device("cpu"))
    assert valid.all() and np.isfinite(logits).all()
    assert len(folds) == 3
    for fold in folds:
        assert not set(fold["heldout_ids"]) & set(fold["train_ids"])
        assert not set(fold["heldout_ids"]) & set(fold["transform_fit_ids"])
