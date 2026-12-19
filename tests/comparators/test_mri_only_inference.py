import inspect

import pytest
import torch

from pact_gbm.exceptions import DataError
from pact_gbm.models.pact import MRIExport, PACTModel


def test_export_and_gene_independence(config):
    model = PACTModel(config.model, None, synthetic=True).eval()
    features = torch.randn(3, 16, 512)
    with torch.no_grad():
        before = model.predict_mri(features=features)
        for p in model.gene.parameters():
            p.normal_(100, 100)
        after = model.predict_mri(features=features)
        exported = MRIExport(model).eval()
        deploy = exported.predict_mri(features=features)
    torch.testing.assert_close(before["logits"], after["logits"], atol=0, rtol=0)
    torch.testing.assert_close(before["logits"], deploy["logits"], atol=1e-6, rtol=1e-6)
    assert set(inspect.signature(model.predict_mri).parameters) == {"images", "features"}
    assert not any(name.startswith(("gene", "aux", "bank")) for name in exported.state_dict())
    with pytest.raises(DataError):
        model.predict_mri()


@pytest.mark.cuda
def test_cuda_actual_device(config):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable on tested environment")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device lacks configured bf16 support")
    model = PACTModel(config.model, None, synthetic=True).cuda()
    features = torch.randn(2, 16, 512, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model.forward_train({"features": features})
    loss = out["logits"].float().sum()
    loss.backward()
    assert torch.isfinite(out["logits"]).all()
