import io
import stat
import tarfile
import zipfile

import pytest

from pact_gbm.data.archive_utils import extract, list_members
from pact_gbm.exceptions import DataError, ResourceError
from pact_gbm.utils.hashing import file_hash


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/drive", "foo/../../evil", "..\\escape"])
def test_zip_traversal(tmp_path, name):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, "bad")
    with pytest.raises(DataError):
        list_members(path)


def test_symlink_and_tar_link(tmp_path):
    path = tmp_path / "link.zip"
    entry = zipfile.ZipInfo("link")
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(entry, "../target")
    with pytest.raises(DataError):
        list_members(path)
    tar = tmp_path / "link.tar"
    with tarfile.open(tar, "w") as t:
        entry = tarfile.TarInfo("link")
        entry.type = tarfile.LNKTYPE
        entry.linkname = "../target"
        t.addfile(entry)
    with pytest.raises(DataError):
        list_members(tar)


def test_raw_immutable_and_idempotent(tmp_path):
    path = tmp_path / "good.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("patient/file.txt", b"raw data")
    digest = file_hash(path)
    one = extract(path, tmp_path / "derived", digest)
    two = extract(path, tmp_path / "derived", digest)
    assert one == two
    assert one["patient/file.txt"].read_bytes() == b"raw data"
    assert file_hash(path) == digest
    with pytest.raises(ResourceError):
        list_members(path, max_bytes=1)


def test_tar_extraction(tmp_path):
    path = tmp_path / "sample.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        entry = tarfile.TarInfo("a.txt")
        entry.size = 3
        archive.addfile(entry, io.BytesIO(b"abc"))
    result = extract(path, tmp_path / "out", file_hash(path))
    assert result["a.txt"].read_bytes() == b"abc"
