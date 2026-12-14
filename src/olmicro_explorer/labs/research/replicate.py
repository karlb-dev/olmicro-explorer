"""Run the matched two-size replications on an existing private HH split."""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

from ..common import check_plan, read, save, sha
from ..suggestion.checkpoints import TOKENIZER

SPLIT = "a3906b4f32adfdc32569d0fb4972b7aa6b9ee84a0d7a6d9a116e8a6ca818d029"
SEEDS = (2718, 3141)
STEPS = {
    "sft": 384,
    "dpo_human": 288,
    "dpo_ai": 288,
    "reward_human": 256,
    "grpo_human": 48,
}


def prepare_small(source, dest):
    """Reuse token IDs only across the two known byte-identical tokenizers."""
    from huggingface_hub import hf_hub_download

    from ...models.loader import checkpoint

    obj = json.loads(gzip.decompress(source.read_bytes()))
    for size in ("3b", "275m"):
        repo, opts = checkpoint(size)
        if size == "3b" and (repo, opts["revision"]) != (obj["model"], obj["revision"]):
            raise ValueError("Expected the original 2.7B split")
        file = hf_hub_download(
            repo, "tokenizer.json", revision=opts["revision"], local_files_only=True
        )
        if sha(file) != TOKENIZER:
            raise ValueError(f"Tokenizer mismatch on {size}")
    obj.update(model=repo, revision=opts["revision"])
    obj["audit"]["parent_sha256"] = sha(source)
    data = gzip.compress(json.dumps(obj, separators=(",", ":")).encode(), mtime=0)
    if dest.exists() and dest.read_bytes() != data:
        raise ValueError("Existing small split differs")
    if not dest.exists():
        dest.write_bytes(data)


def verify(root, small):
    expected = STEPS if small else {k: STEPS[k] for k in ("sft", "dpo_human", "dpo_ai")}
    digests = {}
    manifest = read(root / "manifest.json")
    for stage, steps in expected.items():
        path = root / stage
        if (
            read(path / "trained.json")["updates"] != steps
            or not (path / "complete.json").exists()
        ):
            raise ValueError(f"Incomplete stage {stage}")
        digests[stage] = sha(path / "adapter_model.safetensors")
        if stage.startswith("reward"):
            continue
        rows = [
            json.loads(line)
            for line in (path / "probes.jsonl").read_text().splitlines()
        ]
        if (
            sorted(r["probe_idx"] for r in rows) != sorted(manifest["probe_ids"])
            or len(rows) != 250
        ):
            raise ValueError(f"Wrong evaluation panel in {stage}")
    return digests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--size", choices=["3b", "275m"], required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    a = p.parse_args()
    if sha(a.split) != SPLIT:
        raise ValueError("Expected the pinned seed 1337 training split")
    small = a.size == "275m"
    a.out.mkdir(parents=True, exist_ok=True)
    source = a.split
    if small:
        source = a.out / "small-split.json.gz"
        prepare_small(a.split, source)
    name = ("small-" if small else "big-") + str(a.seed)
    root = a.out / name
    plan = a.out / "plans" / name
    check_plan(
        plan, {"seed": a.seed, "size": a.size, "parent": SPLIT, "split": sha(source)}
    )
    cmd = [
        sys.executable,
        "-m",
        "olmicro_explorer.training.compare",
        "--prepared",
        str(source),
        "--seed",
        str(a.seed),
        "--model",
        a.size,
        "--device",
        "cuda",
        "--checkpoint-layers",
        "--out",
        str(root),
        "--through",
        "replicate-small" if small else "replicate-dpo",
    ]
    if root.exists():
        cmd.append("--resume")
    subprocess.run(cmd, check=True)
    save(root / "verified.json", verify(root, small))
    print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
