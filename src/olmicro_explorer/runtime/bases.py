"""Stage verified snapshots on VM disk. Only real immutable files go to Drive."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_checked(src, dst, expected):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.part")
    try:
        shutil.copyfile(src, tmp)
        if sha(tmp) != expected:
            raise ValueError(f"Bad copy {tmp}")
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def stage(store, cache, offline=False, *, sizes=None):
    from huggingface_hub import hf_hub_download

    for size, item in json.loads((HERE / "bases.json").read_text()).items():
        if sizes is not None and size not in sizes:
            continue
        repo, rev = item["repo"], item["revision"]
        remote = store / "models" / "base" / size / rev
        local = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        for name, expected in item["files"].items():
            backup = remote / name
            target = local / name
            if offline and target.is_file() and sha(target) == expected:
                continue
            if backup.exists():
                if not offline and target.is_file() and sha(target) == expected:
                    continue
                print("Restore", size, name, flush=True)
                copy_checked(backup, target, expected)
                continue
            if offline:
                raise FileNotFoundError(backup)
            if not target.is_file():
                print("Fetch", size, name, flush=True)
                hf_hub_download(repo, name, revision=rev, cache_dir=cache, token=False)
            if sha(target) != expected:
                raise ValueError(f"Unexpected base file {target}")
            print("Persist", size, name, flush=True)
            copy_checked(target, backup, expected)
        print("Verified", size, rev, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("--cache", type=Path, default=Path("/content/olmicro/hf/hub"))
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if not args.store.is_dir() or not (args.store / "models").is_dir():
        p.error("Mount Drive and create the store first")
    stage(args.store, args.cache, args.offline)
