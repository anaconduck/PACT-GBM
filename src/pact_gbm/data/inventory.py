import csv
import gzip
import logging
import os
import tarfile
import zipfile
from pathlib import Path

from pact_gbm.data.archive_utils import list_members
from pact_gbm.exceptions import DataError
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import read_json, write_json

LOG = logging.getLogger(__name__)
EXCLUDED = {".cache", "derived", "cache", "output", "outputs", "fixtures", "synthetic", ".git"}


def raw_files(root: Path) -> list[Path]:
    found = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if d.lower() not in EXCLUDED and not (Path(directory) / d).is_symlink()
        )
        for name in sorted(files):
            if name.endswith(".lock"):
                continue
            path = Path(directory) / name
            if path.is_symlink() and not path.resolve().is_relative_to(root.resolve()):
                raise DataError(f"Dataset symlink escapes root: {path}")
            found.append(path)
    return found


def table_header(path: Path) -> list[str]:
    opener = gzip.open if path.open("rb").read(2) == b"\x1f\x8b" else open
    try:
        with opener(path, "rt", encoding="utf-8-sig") as f:
            line = f.readline(200000)
        return next(csv.reader([line], delimiter="\t" if "\t" in line else ","))
    except (UnicodeError, OSError):
        return []


def inventory(root: Path, cache_path: Path, max_bytes: int, max_ratio: float) -> list[dict]:
    old = read_json(cache_path) if cache_path.exists() else {}
    cache = {}
    rows = []
    for path in raw_files(root):
        st = path.stat()
        key = str(path.resolve())
        signature = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        if key in old and old[key]["signature"] == signature:
            digest = old[key]["sha256"]
        else:
            LOG.info("Hashing %s (%d bytes)", path.name, st.st_size)
            digest = file_hash(path)
        cache[key] = {"signature": signature, "sha256": digest}
        row = {
            "path": str(path.resolve()),
            "relative_path": str(path.relative_to(root)),
            "size": st.st_size,
            "sha256": digest,
            "role": "unclassified",
            "evidence": [],
            "duplicate_of": None,
        }
        if zipfile.is_zipfile(path) or (
            path.name.endswith((".tar", ".tar.gz", ".tgz")) and tarfile.is_tarfile(path)
        ):
            members = list_members(path, max_bytes, max_ratio)
            row.update(
                role="archive",
                members=[m.__dict__ for m in members],
                evidence=[f"{len(members)} validated archive members"],
            )
        elif path.name.lower().endswith((".nii", ".nii.gz")):
            row.update(
                role="mri_volume", evidence=["NIfTI suffix; voxel/header validation deferred to prepare"]
            )
        elif path.suffix.lower() == ".gmt":
            with path.open() as f:
                names = [line.split("\t")[0] for line in f if line.strip()]
            row.update(
                role="hallmark"
                if len(names) == 50 and all(n.startswith("HALLMARK_") for n in names)
                else "other_gene_sets",
                evidence=[f"{len(names)} gene sets"],
            )
        elif path.suffix.lower() == ".dcm":
            row.update(
                role="dicom",
                evidence=[
                    "DICOM candidate; local pydicom series audit and explicit series selection required"
                ],
            )
            try:
                import pydicom

                header = pydicom.dcmread(path, stop_before_pixels=True)
                row["dicom_metadata"] = {
                    k: str(getattr(header, k, ""))
                    for k in [
                        "PatientID",
                        "StudyInstanceUID",
                        "SeriesInstanceUID",
                        "SeriesDescription",
                        "Modality",
                    ]
                }
            except ImportError:
                row["evidence"].append(
                    "pydicom unavailable; install optional imaging dependencies for DICOM audit"
                )
        else:
            h = table_header(path)
            if {"case_id", "label"} <= set(h):
                row["role"] = "labels"
            elif {"sampleID", "age_at_initial_pathologic_diagnosis"} <= set(h):
                row["role"] = "clinical"
            elif sum(x.startswith("TCGA-") for x in h) > 1:
                row["role"] = "expression"
            elif {"uuid", "submitter_id"} <= set(h):
                row["role"] = "uuid_mapping"
            elif {"source_id", "symbol"} <= set(h):
                row["role"] = "annotation"
            row["evidence"] = ["header=" + repr(h[:8])]
        for earlier in rows:
            if earlier["sha256"] == digest:
                row["duplicate_of"] = earlier["relative_path"]
                break
        rows.append(row)
    write_json(cache_path, cache)
    return rows


def resolve_role(rows: list[dict], role: str, override: Path | None = None) -> Path | None:
    if override is not None:
        if not override.is_file():
            raise DataError(f"Configured {role} missing: {override}")
        return override
    matches = [r["path"] for r in rows if r["role"] == role and not r["duplicate_of"]]
    if len(matches) > 1:
        raise DataError(f"Ambiguous {role}; configure one of: {matches}")
    return Path(matches[0]) if matches else None
