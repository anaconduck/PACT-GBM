import csv

from pact_gbm.data.audit import audit
from pact_gbm.smoke import create_fixture


def test_audit_counts_no_synthetic_control_invention(config):
    create_fixture(config.path(config.data.root), n_mri=8, n_gene_only=2)
    config.data.labels_confirmed = config.data.expression_confirmed = True
    config.data.label_source = "synthetic curated fixture"
    result = audit(config)
    assert result["status"] == "RAW_PROCESSABLE"
    assert result["flow"]["mri_discovered"] == 8
    assert result["flow"]["label_eligible_mri"] == 8
    assert result["flow"]["rna_eligible"] == 10
    assert result["flow"]["true_pairs_before_qc"] == 8
    assert result["flow"]["voxel_qc_passed"] == 0
    path = config.path(config.data.root) / "labels.csv"
    rows = list(csv.DictReader(path.open()))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            row["label"] = "gbm"
            writer.writerow(row)
    single = audit(config)
    assert single["status"] == "INCOMPATIBLE"
    assert single["flow"]["mri_classes"] == {"1": 8}


def test_config_unknown_and_path_resolution(tmp_path):
    import pytest
    from pact_gbm.config import load_config
    from pact_gbm.exceptions import DataError
    path = tmp_path / "configs/data.yaml"
    path.parent.mkdir()
    path.write_text("project_root: ..\ndata:\n  unknown_key: 5\n")
    with pytest.raises(DataError, match="Unknown|unknown"):
        load_config(path)
    path.write_text("project_root: ..\n")
    assert load_config(path).path("datasets") == tmp_path / "datasets"
    path.write_text("project_root: ..\ntraining:\n  batch_size: -1\n")
    with pytest.raises(DataError):
        load_config(path)


