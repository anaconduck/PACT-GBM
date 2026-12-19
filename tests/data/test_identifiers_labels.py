import pytest

from pact_gbm.data.identifiers import canonical_id, sample_type, sequence_name
from pact_gbm.data.labels import read_labels
from pact_gbm.exceptions import DataError


@pytest.mark.parametrize("source,expected", [("TCGA-02-0006-01A-01R-1234-01", "TCGA-02-0006"),
                                             ("UCSF-PDGM-004", "UCSF-PDGM-0004"),
                                             ("ucsf-pdgm-0004", "UCSF-PDGM-0004")])
def test_canonical(source, expected):
    assert canonical_id(source) == expected


def test_uuid_mapping_and_invalid():
    assert canonical_id("uuid", {"UUID": "TCGA-AA-0001-01"}) == "TCGA-AA-0001"
    for value in ["some-1234567890", "TCGA-AA-0001junk", "uuid"]:
        with pytest.raises(DataError):
            canonical_id(value)
    assert sample_type("TCGA-AA-0001-02A") == "02"


def test_sequence_nonambiguity():
    assert sequence_name("Pre-operative_NIfTI_and_Segmentations/TCGA-AA-0001_t1Gd.nii.gz") == "t1ce"
    assert sequence_name("TCGA-AA-0001_t1Gd.nii.gz") == "t1ce"
    assert sequence_name("foo_t1.nii.gz") == "t1"
    assert sequence_name("foo_GlistrBoost.nii.gz") is None


def test_historic_labels_rejected(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text("case_id,label\nTCGA-AA-0001,gbm\n")
    with pytest.raises(DataError, match="provenance"):
        read_labels(p, False, "TCGA-GBM")
    assert read_labels(p, True, "curated source")["TCGA-AA-0001"]["label"] == 1
    p.write_text("case_id,label\nTCGA-AA-0001,lgg\n")
    with pytest.raises(DataError, match="Unsupported"):
        read_labels(p, True, "historic")
