"""Validated streaming archives, with selective and resumable extraction."""
import shutil
import stat
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from pact_gbm.exceptions import DataError, ResourceError
from pact_gbm.utils.hashing import file_hash
from pact_gbm.utils.io import atomic_path, read_json, write_json


@dataclass
class Member:
    name: str
    size: int
    compressed: int


def safe_name(name: str) -> None:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or ":" in name or "\x00" in name:
        raise DataError(f"Unsafe archive path: {name}")


def list_members(path: Path, max_bytes: int = 100_000_000_000,
                 max_ratio: float = 1000.0) -> list[Member]:
    members = []
    seen = set()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for m in archive.infolist():
                safe_name(m.filename)
                if stat.S_ISLNK(m.external_attr >> 16):
                    raise DataError(f"Archive symlink rejected: {m.filename}")
                if not m.is_dir():
                    members.append(Member(m.filename, m.file_size, m.compress_size))
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            for m in archive:
                safe_name(m.name)
                if not m.isfile() and not m.isdir():
                    raise DataError(f"Archive link or special file rejected: {m.name}")
                if m.isfile():
                    members.append(Member(m.name, m.size, m.size))
    else:
        raise DataError(f"Not a multi-file archive: {path}")
    for m in members:
        if m.name in seen:
            raise DataError(f"Duplicate archive member: {m.name}")
        seen.add(m.name)
        if m.size / max(m.compressed, 1) > max_ratio:
            raise ResourceError(f"Archive compression ratio exceeds limit: {m.name}")
    total = sum(m.size for m in members)
    if total > max_bytes or total / max(path.stat().st_size, 1) > max_ratio:
        raise ResourceError(f"Archive expansion exceeds limit: {total} bytes")
    return members


def _copy_bounded(source: BinaryIO, destination: Path, size: int) -> None:
    written = 0
    with atomic_path(destination) as tmp:
        with tmp.open("wb") as f:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                written += len(block)
                if written > size:
                    raise DataError("Archive member exceeds declared size")
                f.write(block)
        if written != size:
            raise DataError("Truncated archive member")


def extract(path: Path, destination_root: Path, archive_hash: str, names: set[str] | None = None,
            max_bytes: int = 100_000_000_000, max_ratio: float = 1000.0) -> dict[str, Path]:
    members = list_members(path, max_bytes, max_ratio)
    selected = [m for m in members if names is None or m.name in names]
    if names is not None and names - {m.name for m in members}:
        raise DataError("Requested archive member does not exist")
    destination_root.mkdir(parents=True, exist_ok=True)
    if sum(m.size for m in selected) > shutil.disk_usage(destination_root).free:
        raise ResourceError("Insufficient disk space for extraction")
    target = destination_root / archive_hash
    ledger_path = target / "extraction.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"archive_hash": archive_hash, "members": {}}
    out = {}
    is_zip = zipfile.is_zipfile(path)
    with (zipfile.ZipFile(path) if is_zip else tarfile.open(path)) as archive:
        for m in selected:
            dest = target / m.name
            if not dest.resolve().is_relative_to(target.resolve()):
                raise DataError("Extraction path escaped destination")
            cached = ledger["members"].get(m.name)
            if not (dest.is_file() and cached and dest.stat().st_size == m.size and file_hash(dest) == cached["sha256"]):
                source = archive.open(m.name) if is_zip else archive.extractfile(m.name)
                with source:
                    _copy_bounded(source, dest, m.size)
                ledger["members"][m.name] = {"size": m.size, "sha256": file_hash(dest)}
                write_json(ledger_path, ledger)
            out[m.name] = dest
    return out
