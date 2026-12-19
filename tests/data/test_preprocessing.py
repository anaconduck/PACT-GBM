import nibabel as nib
import numpy as np
import pytest

from pact_gbm.config import PreprocessingConfig
from pact_gbm.data.mri_preprocessing import preprocess
from pact_gbm.data.pathway_scoring import FoldPathwayTransform, mean_rank_scores
from pact_gbm.data.rna_preprocessing import read_expression
from pact_gbm.exceptions import DataError


def test_rank_ties_and_coverage():
    a, valid, coverage = mean_rank_scores(np.array([[1., 2., 2., 4.]]), ["A", "B", "C", "D"],
                                         {"one": {"B", "C"}, "two": {"Q"}}, min_genes=1, min_coverage=.2)
    assert a[0, 0] == .5
    assert valid.tolist() == [[True, False]]
    assert coverage[1]["measured"] == 0


def test_train_only_standardizer():
    train = np.array([[1., 4.], [3., 4.]])
    transform = FoldPathwayTransform().fit(["a", "b"], train, np.ones_like(train, dtype=bool))
    result, valid = transform.transform(np.array([[101., 9.]]), np.ones((1, 2), dtype=bool))
    assert transform.mean.tolist() == [2., 4.]
    assert result.tolist() == [[99., 0.]]
    assert valid.tolist() == [[True, False]]


def test_expression_scales_duplicates_orientation(tmp_path):
    p = tmp_path / "rna.tsv"
    p.write_text("gene\tTCGA-AA-0001-01\tTCGA-AA-0002-01\nA\t2\t4\nA\t4\t6\nB\t8\t10\n")
    log, meta = read_expression(p, "log_normalized_expression", True)
    assert log.loc["A"].tolist() == [3., 5.]
    assert meta["transform"] == "identity"
    raw, meta = read_expression(p, "raw_counts", True)
    assert np.isclose(raw.loc["A"].iloc[0], np.log2(6/14*1e6+1))
    p.write_text("sample\tA\tB\nTCGA-AA-0001-01\t3\t5\nTCGA-AA-0002-01\t4\t6\n")
    transposed, _ = read_expression(p, "normalized_expression", True)
    assert transposed.shape == (2, 2)
    assert transposed.loc["A", "TCGA-AA-0001-01"] == 3
    with pytest.raises(DataError):
        read_expression(p, "log_normalized_expression", False)


def test_mri_ras_shared_geometry_and_nonfinite(tmp_path):
    coords = np.indices((18, 20, 16))
    support = ((coords[0]-9)/6)**2+((coords[1]-10)/7)**2+((coords[2]-8)/5)**2 < 1
    base = np.where(support, 100+coords[0]+coords[1]**2, 0).astype(np.float32)
    paths = {}
    for seq in ["t1", "t1ce", "t2", "flair"]:
        paths[seq] = tmp_path / (seq+".nii.gz")
        nib.save(nib.Nifti1Image(base, np.diag([-1., -1., 1., 1.])), paths[seq])
    meta = preprocess(paths, PreprocessingConfig(), tmp_path / "prepared.npz")
    with np.load(tmp_path / "prepared.npz") as obj:
        assert obj["images"].shape == (16, 4, 224, 224)
        np.testing.assert_array_equal(obj["images"][:, 0], obj["images"][:, 3])
    assert nib.aff2axcodes(np.asarray(meta["ras_affine"])) == ("R", "A", "S")
    base[9, 10, 8] = np.nan
    nib.save(nib.Nifti1Image(base, np.eye(4)), paths["t1"])
    with pytest.raises(DataError, match="Nonfinite"):
        preprocess(paths, PreprocessingConfig(), tmp_path / "bad.npz")
