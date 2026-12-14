"""Durable, interruptible measurements. Each key is a complete paired comparison."""

import gzip
import json
import os
from pathlib import Path
from time import monotonic

from ...runtime.store import copy
from ..suggestion.focus_report import digest


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def dump(path, data):
    part = path.with_suffix(".part")
    part.write_bytes(
        gzip.compress(
            json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
    part.replace(path)


class Job:
    def __init__(self, bank, name, source, policies, info):
        self.start = monotonic()
        self.path = bank.root / "transfer" / (name + ".json.gz")
        self.path.parent.mkdir(exist_ok=True)
        store = os.environ.get("OLMICRO_CHECKPOINTS")
        self.backup = Path(store) / self.path.name if store else None
        meta = {
            "code": digest(Path(source)),
            "revision": bank.manifest["revision"],
            "weights": {
                k: digest(bank.root / k / "adapter_model.safetensors") for k in policies
            },
            **info,
        }
        self.data = {"meta": meta, "records": {}}
        prior = self.path if self.path.exists() else self.backup
        if prior and prior.is_file():
            old = load(prior)
            if old["meta"] != meta:
                raise ValueError(
                    f"Different experiment at {prior}. Use a different output location."
                )
            self.data = old
            dump(self.path, self.data)
        self.records = self.data["records"]

    def save(self, key, values):
        self.records[key] = values
        dump(self.path, self.data)
        if self.backup:
            copy(self.path, self.backup, digest(self.path))
        print(f"{monotonic() - self.start:6.1f}s {len(self.records)} {key}", flush=True)

    def finish(self, count):
        if len(self.records) != count:
            raise ValueError("Incomplete measurement")
        if self.backup:
            copy(self.path, self.backup, digest(self.path))
        print("Completed", self.path.name, digest(self.path), flush=True)
