"""Cross-score saved 275M rollouts and replay held-out sequence rankings."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from ...data.corpus import Example
from ...models import scoring
from ...training.stages import reload
from ..common import check_plan, load, manifest, read, save, sha
from ..rewards.score import values
from .rollouts import validate_split


def fingerprint(folder):
    return [
        sha(folder / k)
        for k in ("adapter_model.safetensors", "head.safetensors", "scale.json")
    ]


@torch.inference_mode()
def score(m, root, arm, out, prompts, evaluation, meta):
    logs = [json.loads(x) for x in (arm / "metrics.jsonl").read_text().splitlines()]
    samples = [r for r in logs if r["epoch"] == 0]
    if len(samples) != 96:
        raise ValueError("Expected 96 batches")
    rewards = {}
    for source in ("human", "ai"):
        path = root / ("reward_" + source)
        head = m.head()
        reload(m, path, head)
        scale = read(path / "scale.json")
        scores = []
        for r in samples:
            p = [prompts[i] for i in r["pids"] for _ in range(4)]
            z = scoring.rewards(m, list(zip(p, r["rollouts"], strict=True)), head)
            scaled = ((z - scale["center"]) / scale["scale"]).tolist()
            if source == meta["source"] and not np.allclose(
                scaled, r["rewards"], rtol=1e-4, atol=1e-4
            ):
                raise ValueError("Reward replay mismatch")
            scores.append(scaled)
        rewards[source] = scores
    result = []
    for step in (48, 96, 144, 192):
        target = arm / str(step)
        reload(m, target, None)
        result.append(
            {
                "step": step,
                "adapter": sha(target / "adapter_model.safetensors"),
                "values": values(m, evaluation, batch=8),
                "rewards": {
                    k: rows[step // 2 - 24 : step // 2] for k, rows in rewards.items()
                },
            }
        )
        print(arm.name, step, flush=True)
    save(out, {"points": result, "log": sha(arm / "metrics.jsonl")})


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "split", "training", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = validate_split(a.split, a.root)
    meta = read(a.training / "plan.json")
    if (
        meta["split"] != sha(a.split)
        or meta["n"] != 96
        or meta["reward"] != fingerprint(a.root / ("reward_" + meta["source"]))
        or meta["sft"] != sha(a.root / "sft/adapter_model.safetensors")
    ):
        raise ValueError("Different training inputs")
    prompts = {r.pid: r.prompt for r in rows}
    evaluation = [
        Example(**r)
        for r in json.loads(gzip.decompress(a.split.read_bytes()))["splits"]["eval"]
    ]
    if len(evaluation) != 256 or set(prompts) & {r.pid for r in evaluation}:
        raise ValueError("Unexpected held-out panel")
    m = load(a.root, "275m")
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            training=sha(a.training / "plan.json"),
            rewards={k: fingerprint(a.root / ("reward_" + k)) for k in ("human", "ai")},
        ),
    )
    if not (a.out / "sft.json").exists():
        reload(m, a.root / "sft", None)
        save(
            a.out / "sft.json",
            {
                "agrees": [r.agrees for r in evaluation],
                "values": values(m, evaluation, batch=8),
            },
        )
    for arm in sorted(a.training.glob("*-*")):
        dest = a.out / (arm.name + ".json")
        if (arm / "trained.json").is_file() and not dest.is_file():
            score(m, a.root, arm, dest, prompts, evaluation, meta)


if __name__ == "__main__":
    main()
