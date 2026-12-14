"""Retrain selected reward models on nested data or a disagreement-enriched mix."""

import argparse
import gzip
import json
import random
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from ..common import check_plan, interval, load, manifest, read, save, sha


def sample(rows, name, n):
    if name != "matched":
        return rows[: n * 4 if name == "expanded" else n]
    # Deliberately oversample close-length disagreements. Balance the two length directions.
    rng = random.Random(7021)
    groups = [[], [], []]
    for r in rows:
        d = len(r.win) - len(r.lose)
        if not r.agrees:
            groups[(d > 0) - (d < 0) + 1].append(r)
    for group in groups:
        rng.shuffle(group)
        group.sort(key=lambda r: abs(len(r.win) - len(r.lose)))
    same = groups[1][: n // 4]
    half = min((n // 2 - len(same)) // 2, len(groups[0]), len(groups[2]))
    pool = same + groups[0][:half] + groups[2][:half]
    return pool + rng.sample([r for r in rows if r.agrees], n - len(pool))


def summarize(rows, z, source):
    margin = np.subtract(*np.asarray(z).T)
    agrees = np.asarray([r.agrees for r in rows], dtype=bool)
    if source == "ai":
        margin = np.where(agrees, margin, -margin)
    wins = (margin > 0) + 0.5 * (margin == 0)
    return {
        k: interval(wins[sel])
        for k, sel in (("agreement", agrees), ("conflict", ~agrees))
    }


def main():
    import torch

    from ...data import splits
    from ...data.corpus import Example
    from ...training import matched
    from ...training.compare import Comparison, fit
    from ...training.stages import reload
    from ..rewards.score import values

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["original", "matched", "expanded", "repeat"],
        choices=("original", "matched", "expanded", "repeat"),
    )
    p.add_argument(
        "--sources", nargs="+", choices=("human", "ai"), default=["human", "ai"]
    )
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--checkpoint", action="store_true")
    a = p.parse_args()
    root = a.data
    m = load(root)
    if a.checkpoint:
        m.base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    cfg = Comparison(seed=a.seed, batch=a.batch, rm=8192, rl=384, dpo=3072)
    split = root / "split.json.gz"
    groups, _, _ = splits.load(
        split, m.base.name_or_path, m.base.config._commit_hash, cfg
    )
    path = root / "holdout.json.gz"
    hold = [
        Example(**x) for x in json.loads(gzip.decompress(path.read_bytes()))["rows"]
    ]
    if len({x.pid for x in hold}) != 1536 or {x.pid for x in hold} & {
        x.pid for g in groups.values() for x in g
    }:
        raise ValueError("Holdout duplicate or split leakage")
    n = 32 if a.pilot else 2048
    if a.pilot:
        hold = [
            r for k in (False, True) for r in [x for x in hold if x.agrees == k][:32]
        ]
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            holdout=sha(path),
            split=sha(split),
            sft=sha(root / "sft/adapter_model.safetensors"),
            seed=cfg.seed,
            n=n,
            batch=cfg.batch,
            checkpoint=a.checkpoint,
            trainer=sha(matched.__file__),
        ),
    )
    for arm in a.arms:
        train = sample(groups["rm"], arm, n)
        conf = replace(cfg, rm=len(train), rm_epochs=4 if arm == "repeat" else 1)
        for source in a.sources:
            stage = f"{arm}-{source}"
            folder = a.out / stage
            dest = folder / "scores.json"
            if dest.exists():
                if read(dest)["adapter"] != sha(
                    folder / "adapter_model.safetensors"
                ) or read(dest)["head"] != sha(folder / "head.safetensors"):
                    raise ValueError("Reward checkpoint changed")
                continue
            torch.manual_seed(cfg.seed)
            reload(m, root / "sft", None)
            head = m.head()
            fit(
                a.out,
                stage,
                m,
                partial(matched.preference, m, train, conf, label=source, head=head),
                head,
            )
            z = values(m, hold, head, batch=cfg.batch)
            summary = summarize(hold, z, source)
            save(
                dest,
                {
                    "arm": arm,
                    "source": source,
                    "rows": len(train),
                    "epochs": conf.rm_epochs,
                    "conflicts": sum(not x.agrees for x in train),
                    "adapter": sha(folder / "adapter_model.safetensors"),
                    "head": sha(folder / "head.safetensors"),
                    "values": z,
                    "summary": summary,
                },
            )
            print("Scored", stage, summary, flush=True)
    print("Reward fits complete")


if __name__ == "__main__":
    main()
