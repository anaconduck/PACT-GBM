from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import numpy as np
import pytest
from pact_gbm.exceptions import DataError
from pact_gbm.utils.io import read_json, save_npz
from pact_transfer.model import predict_primary

spec = spec_from_file_location(
    "external_kernel", Path(__file__).resolve().parents[1] / "external_data/evaluate.py"
)
kernel = module_from_spec(spec)
spec.loader.exec_module(kernel)


def test_external_kernel_report(tmp_path):
    out = tmp_path / "outputs/smoke"
    x = np.linspace(-1, 1, 12)[:, None]
    paths = {}
    probs = []
    for i, b in enumerate((-1.0, 0.5)):
        state = dict(
            center=np.zeros(1),
            scale=np.ones(1),
            basis=np.array([[1.0]]),
            gamma=1.0,
            dual=np.array([1.0]),
            bias=b,
        )
        paths[i] = out / f"{i}.npz"
        save_npz(paths[i], **state)
        probs.append(predict_primary(x, state))
    p = kernel.ensemble(paths, x)
    np.testing.assert_allclose(p, np.mean(probs, axis=0))
    rows = [dict(patient_id=str(i), label=i % 2) for i in range(len(x))]
    internal = dict(accuracy=0.5, auroc=0.5)
    kernel.report(out, internal, rows, p, [], {})
    m = read_json(out / "summary.json")["metrics"]
    assert m["threshold"] == 0.5 and m["correct"] == sum((p >= 0.5) == np.arange(len(p)) % 2)
    assert (out / "S07_external.pdf").is_file() and (out / "confusion_all.pdf").is_file()
    with pytest.raises(DataError):
        kernel.report(out, internal, rows + rows, p, [], {})
