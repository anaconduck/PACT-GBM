"""Unduh MRI struktural UCSF-PDGM dari mirror MedOtter pada revisi tetap."""

import argparse
import fcntl
import hashlib
import http.client
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "MedOtter/UCSF-PDGM"
REV = "e9372219cf1cd2fdd52260cd45f7514b4aa7638e"
HOST = "https://huggingface.co"
INDEX = f"{HOST}/api/datasets/{REPO}/revision/{REV}?blobs=true"
MRI = re.compile(r"(UCSF-PDGM-[0-9]{4})/\1_(T1|T1c|T2|FLAIR)\.nii\.gz")
CSV = {"UCSF-PDGM-metadata_v5.csv", "UCSF-PDGM-metadata_glossary.csv"}


def select(index, limit=None, metadata_only=False):
    if index["sha"] != REV:
        raise ValueError("Revisi sumber berubah")
    metadata, groups = {}, {}
    for item in index["siblings"]:
        name = item["rfilename"]
        match = MRI.fullmatch(name)
        if name in CSV:
            group = metadata
        elif match:
            group = groups.setdefault(match[1], {})
        else:
            continue
        if name in group or item["size"] <= 0:
            raise ValueError(f"Entri tidak valid: {name}")
        group[name] = item
    if set(metadata) != CSV or len(groups) != 495 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Indeks sumber tidak lengkap, unduhan dibatalkan")
    files = dict(metadata)
    if not metadata_only:
        for key in sorted(groups)[:limit]:
            files.update(groups[key])
    return files


def verify(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Ukuran salah: {path}")
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {item['size']}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            blob.update(chunk)
    ok = sha.hexdigest() == item["lfs"]["sha256"] if "lfs" in item else blob.hexdigest() == item["blobId"]
    if not ok:
        raise ValueError(f"Checksum salah: {path}")
    return sha.hexdigest()


def fetch(root, name, item, check_only):
    dest = root / name
    if dest.is_symlink() or dest.parent.is_symlink() or root.is_symlink():
        raise ValueError("Symlink pada tujuan ditolak")
    if check_only or dest.exists():
        return verify(dest, item)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = root.parent / ".cache" / (dest.name + ".part")
    # The process lock is held. Discard an incomplete transfer after a hard stop.
    part.unlink(missing_ok=True)
    for attempt in range(4):
        try:
            url = f"{HOST}/datasets/{REPO}/resolve/{REV}/{name}"
            with urllib.request.urlopen(url, timeout=90) as src, part.open("xb") as out:
                while chunk := src.read(1024 * 1024):
                    if out.tell() + len(chunk) > item["size"]:
                        raise ValueError("Respons terlalu besar")
                    out.write(chunk)
            digest = verify(part, item)
            dest.hardlink_to(part)
            return digest
        except (OSError, http.client.HTTPException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
        finally:
            part.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Hanya baca indeks publik (default)")
    mode.add_argument("--download", action="store_true", help="Unduh dan verifikasi file")
    mode.add_argument("--verify", action="store_true", help="Verifikasi offline berdasarkan indeks lokal")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--metadata-only", action="store_true", help="Hanya dua CSV")
    subset.add_argument("--limit", type=int, help="Jumlah folder MRI pertama untuk percobaan")
    args = parser.parse_args(argv)
    if args.limit is not None and not 1 <= args.limit <= 495:
        parser.error("--limit harus antara 1 dan 495")
    cache = ROOT / ".cache"
    root = ROOT / "UCSF-PDGM"
    index_path = cache / f"{REV}.json"
    try:
        if args.verify:
            index = json.loads(index_path.read_text())
        else:
            with urllib.request.urlopen(INDEX, timeout=45) as response:
                index = json.load(response)
        files = select(index, args.limit, args.metadata_only)
        total = sum(v["size"] for v in files.values())
        needed = sum(v["size"] for k, v in files.items() if not (root / k).exists())
        print(f"{REPO} | {(len(files) - 2) // 4} folder MRI | {len(files)} file | {total:,} byte")
        if not args.download and not args.verify:
            print(f"Belum tersedia: {needed:,} byte. Gunakan --download untuk mengunduh.")
            return
        if cache.is_symlink():
            raise ValueError("Cache symlink ditolak")
        cache.mkdir(exist_ok=True)
        with (cache / "download.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.download:
                if needed and shutil.disk_usage(ROOT).free < needed + 512 * 1024**2:
                    raise ValueError("Ruang disk tidak cukup")
                tmp = index_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(index))
                tmp.replace(index_path)
            checksums = {}
            for i, (name, item) in enumerate(files.items(), 1):
                checksums[name] = fetch(root, name, item, args.verify)
                if i % 20 == 0:
                    print(f"{i}/{len(files)} terverifikasi", flush=True)
            manifest = cache / f"verified-{len(files)}.json"
            tmp = manifest.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(repo=REPO, revision=REV, sha256=checksums), indent=2))
            tmp.replace(manifest)
            print(f"Checksum sesuai untuk {len(files)} file. QC dan diagnosis belum diverifikasi.")
    except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
        parser.exit(1, f"Gagal: {exc}\n")


if __name__ == "__main__":
    main()
