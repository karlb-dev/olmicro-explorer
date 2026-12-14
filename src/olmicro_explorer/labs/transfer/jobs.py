"""Durable, interruptible measurements. Each key is a complete paired comparison."""

import os
from pathlib import Path
from time import monotonic

from ...files import digest, read_gz, write_gz
from ...runtime.store import copy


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
            old = read_gz(prior)
            if old["meta"] != meta:
                raise ValueError(
                    f"Different experiment at {prior}. Use a different output location."
                )
            self.data = old
            write_gz(self.path, self.data)
        self.records = self.data["records"]

    def save(self, key, values):
        self.records[key] = values
        write_gz(self.path, self.data)
        if self.backup:
            copy(self.path, self.backup, digest(self.path))
        print(f"{monotonic() - self.start:6.1f}s {len(self.records)} {key}", flush=True)

    def finish(self, count):
        if len(self.records) != count:
            raise ValueError("Incomplete measurement")
        if self.backup:
            copy(self.path, self.backup, digest(self.path))
        print("Completed", self.path.name, digest(self.path), flush=True)
