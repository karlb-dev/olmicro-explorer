"""Run all frozen 3B HH models on the new, label-stratified holdout."""

import gzip
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic

import torch

from ...data.corpus import Example
from ...evaluation.held_out import STAGES
from ...models import scoring
from ...models.loader import load_model
from ...models.lora import Model
from ...training.matched import length
from ...training.stages import reload


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    part = path.with_suffix(".tmp")
    part.write_bytes(
        gzip.compress(
            json.dumps(value, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
    part.replace(path)


def startup(root, folder):
    manifest = read(root / "manifest.json")
    path = folder / "holdout.json.gz"
    obj = json.loads(gzip.decompress(path.read_bytes()))
    if obj["revision"] != manifest["revision"] or obj["plan"] != sha(
        Path(__file__).with_name("plan.md")
    ):
        raise ValueError("Study changed")
    tok, base = load_model("3b", revision=obj["revision"], device="cuda")
    return Model(base, tok), [Example(**x) for x in obj["rows"]], manifest


def fingerprints(root, name):
    return {
        file: sha(root / name / file)
        for file in ("adapter_model.safetensors", "head.safetensors")
        if (root / name / file).is_file()
    }


@torch.no_grad()
def values(model, examples, head=None, batch=16):
    by_pid = {}
    for group in scoring.batches(examples, batch, length):
        pairs = scoring.comparisons(group)
        z = (
            scoring.rewards(model, pairs, head)
            if head is not None
            else scoring.sequence_logps(model, pairs)
        )
        if not torch.isfinite(z).all():
            raise ValueError("Non-finite score")
        by_pid.update(
            (x.pid, v) for x, v in zip(group, z.view(-1, 2).tolist(), strict=True)
        )
    return [by_pid[x.pid] for x in examples]


def main(root, folder):
    start = monotonic()
    model, rows, _ = startup(root, folder)
    result = {
        "code": sha(Path(__file__)),
        "input": sha(folder / "holdout.json.gz"),
        "ids": [x.pid for x in rows],
        "models": {},
    }
    for name in STAGES:
        head = model.head() if name.startswith("reward_") else None
        reload(model, root / name, head)
        result["models"][name] = {
            "hashes": fingerprints(root, name),
            "scores": values(model, rows, head),
        }
        write(folder / "scores.json.gz", result)
        print(round(monotonic() - start, 1), name, len(rows), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
