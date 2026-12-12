"""Inventory the exact raw follow-up artifacts. Reuse the files checkpointed during each job."""

from pathlib import Path

from .pack import RUNS
from .store import copy, read, sha, write

ADAPTERS = ("oracle-sft", "shuffled-sft")
FILES = {
    "3b": ("lab14.json", "retention.json.gz", "registry.json.gz", "wording.json.gz"),
    "275m": (
        "queries.json.gz",
        "controls.json.gz",
        "order.json.gz",
        *(
            f"{a}/{f}"
            for a in ADAPTERS
            for f in ("adapter_config.json", "adapter_model.safetensors", "README.md")
        ),
    ),
}
AREA = "outputs/followup-1337"


def inventory():
    return {
        key: Path(RUNS[size]) / "followup" / key
        for size, keys in FILES.items()
        for key in keys
    }


def check(store):
    meta = read(store / "followup.json")
    return set(meta) == set(inventory()) and all(
        path.is_file() and sha(path) == meta[key] for key, path in inventory().items()
    )


def publish(store):
    files = inventory()
    if not any(f.is_file() for f in files.values()):
        return
    if not all(f.is_file() for f in files.values()):
        raise ValueError(
            "Complete all follow-up runs before publishing this comparison"
        )
    meta = {key: sha(f) for key, f in files.items()}
    for key, path in files.items():
        dest = store / AREA / key
        if dest.is_file() and sha(dest) != meta[key]:
            raise ValueError(f"Different saved measurement at {dest}")
        copy(path, dest, meta[key])
    write(store / "followup.json", meta)
    print("Verified follow-up measurements and both learned 275M adapters", flush=True)


def recover(store):
    meta = read(store / "followup.json")
    if not meta:
        return
    files = inventory()
    if set(meta) != set(files):
        raise ValueError("Incomplete follow-up manifest")
    for key, path in files.items():
        copy(store / AREA / key, path, meta[key])
    print("Recovered follow-up datasets and both learned 275M adapters", flush=True)
