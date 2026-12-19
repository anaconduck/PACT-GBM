import hashlib
import io
import json
import runpy
from pathlib import Path

import pytest


def test_external_download(tmp_path, monkeypatch):
    module = runpy.run_path(str(Path(__file__).parents[1] / "external_data/download.py"))
    main = module["main"]
    root = tmp_path / "outputs/smoke"
    root.mkdir(parents=True)
    monkeypatch.setitem(main.__globals__, "ROOT", root)
    data = b"sample"
    sha = hashlib.sha256(data).hexdigest()
    blob = hashlib.sha1(b"blob 6\0sample", usedforsecurity=False).hexdigest()
    entries = [dict(rfilename=name, size=6, blobId=blob) for name in module["CSV"]]
    for i in range(495):
        key = f"UCSF-PDGM-{i:04d}"
        for seq in ("T1", "T1c", "T2", "FLAIR", "segmentation"):
            entries.append(dict(rfilename=f"{key}/{key}_{seq}.nii.gz", size=6, lfs=dict(sha256=sha)))
    entries.append(dict(rfilename="../escape.csv", size=1))
    index = json.dumps(dict(sha=module["REV"], siblings=entries)).encode()
    requests = []

    def fake(url, timeout):
        if url == module["INDEX"]:
            return io.BytesIO(index)
        requests.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr("urllib.request.urlopen", fake)
    main([])
    assert not requests and not list(root.iterdir())
    (root / ".cache").mkdir()
    (root / ".cache" / "UCSF-PDGM-metadata_v5.csv.part").write_bytes(b"interrupted")
    for _ in range(2):
        main(["--download", "--limit", "1"])
    assert len(requests) == 6 and len(list(root.rglob("*.nii.gz"))) == 4
    assert not any("segmentation" in r or "escape" in r for r in requests)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("offline"))
    main(["--verify", "--limit", "1"])
    dest = next(root.rglob("*.nii.gz"))
    dest.write_bytes(b"broken")
    with pytest.raises(SystemExit) as exc:
        main(["--verify", "--limit", "1"])
    assert exc.value.code == 1 and dest.read_bytes() == b"broken"
