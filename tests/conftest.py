import numpy as np
import pytest
import torch

from pact_gbm.config import Config


@pytest.fixture(autouse=True)
def deterministic_test():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    np.random.seed(17)


@pytest.fixture
def config(tmp_path):
    cfg = Config(project_root=str(tmp_path), output="outputs/smoke", synthetic=True)
    cfg.data.root = "outputs/smoke/raw"
    cfg.data.derived = "outputs/smoke/derived"
    cfg.model.device = "cpu"
    cfg.training.max_epochs = 2
    cfg.training.patience = 2
    cfg.experiments.folds = 2
    cfg.experiments.seeds = [17]
    return cfg
