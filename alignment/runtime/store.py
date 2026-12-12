"""Verify and install the Olmicro archive catalog. Runs with standard Python only."""

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

STORE = Path("/content/drive/MyDrive/olmicro")
REQUIRED = {
    "source/code",
    "models/3b",
    "models/275m",
    "outputs/3b",
    "outputs/275m",
    "data/prepared",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + f".{os.getpid()}.part")
    part.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    part.replace(path)


def copy(src, dst, checksum):
    if dst.exists() and sha(dst) == checksum:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.part")
    shutil.copyfile(src, tmp)
    if sha(tmp) != checksum:
        raise ValueError(f"Copy failed {src}")
    tmp.replace(dst)


def install(path, root, entry):
    if sha(path) != entry["sha256"]:
        raise ValueError(f"Invalid file {path}")
    with tarfile.open(path) as f:
        members = f.getmembers()
        if len(members) != entry["files"] or any(not m.isfile() for m in members):
            raise ValueError("Archive contents mismatch")
        f.extractall(root, filter="data")


def sync(root, store, incoming=None):
    catalog = read(store / "catalog.json")
    entries = read(incoming) if incoming else catalog
    if incoming and not entries:
        raise ValueError("No upload manifest")
    if set(catalog) | set(entries) != REQUIRED:
        raise ValueError("Incomplete catalog")
    for key, entry in entries.items():
        area, name = key.split("/")
        slug = f"{name}-{entry['sha256'][:16]}.tgz"
        dest = store / area / slug
        print("Checking", key, flush=True)
        path = root / (area + "-" + name + ".tgz")
        if incoming:
            install(path, root, entry)
            copy(path, dest, entry["sha256"])
            catalog[key] = entry
        else:
            copy(dest, path, entry["sha256"])
            install(path, root, entry)
    if incoming:
        write(store / "catalog.json", catalog)
    print("Catalog verified", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=STORE)
    p.add_argument("--incoming", type=Path)
    args = p.parse_args()
    if not args.store.is_dir() or (
        args.store == STORE and not os.path.ismount("/content/drive")
    ):
        p.error("Mount Google Drive first")
    sync(Path.cwd(), args.store, args.incoming)


if __name__ == "__main__":
    main()
