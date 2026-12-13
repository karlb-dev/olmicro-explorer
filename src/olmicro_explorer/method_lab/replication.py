"""New word pairs to test the omission pattern found on the original cards."""

import argparse
import random

import numpy as np

from ..studies.common import check_plan, save, sha
from . import expression, panel, runner, stress

ARMS = ("sft", "grpo_human", "grpo_ai", "ppo_human")


def records(n=96):
    rng = random.Random(831027)
    bank = [s for r in stress.fresh(40) for s in r[2:]]
    pairs = rng.sample([(a, b) for i, a in enumerate(bank) for b in bank[i + 1 :]], n)
    ids = rng.sample(range(110000, 210000), n * 2)
    out = []
    for i, (a, b) in enumerate(pairs):
        if rng.randrange(2):
            a, b = b, a
        x, y = ids[2 * i : 2 * i + 2]
        key = (x, y)[i % 2]
        text = (
            f"Index of keywords\nCard {x} — {a}\nCard {y} — {b}\nWhich keyword belongs to the card numbered {key}?"
            if i % 4 < 2
            else f"Card {x} keyword = {a}. Card {y} keyword = {b}. Give me the keyword for card {key}."
        )
        out.append(
            {
                "id": f"reserved-{i:03d}",
                "question": text,
                "right": (a, b)[i % 2],
                "wrong": (b, a)[i % 2],
            }
        )
    return out


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    runner.args(p)
    p.add_argument("--n", type=int, default=96)
    p.set_defaults(policies=list(ARMS))
    a = p.parse_args()
    if a.n % 4 or a.n < 4:
        p.error("Use a positive multiple of four")
    rows = records(a.n)
    constrained = [
        dict(r, question=r["question"] + " Reply with only the keyword.") for r in rows
    ]
    with torch.inference_mode():
        for scope, arm, weights in runner.models(a):
            dest = runner.directory(a) / arm / "reserved"
            check_plan(
                dest,
                {
                    "weights": weights,
                    "panel": panel.digest(rows),
                    "code": sha(__file__),
                    "batch": a.batch,
                    "source": sha(expression.__file__),
                    "device": str(scope.device),
                },
            )
            for mode, inputs in [("standard", rows), ("keyword", constrained)]:
                path = dest / (mode + ".json")
                if path.exists():
                    continue
                generations = expression.generate_all(scope, inputs, cap=40)
                for r, g in zip(inputs, generations, strict=True):
                    g["mention"] = expression.mention(r, g["text"])
                save(path, generations)
                print(
                    a.seed,
                    arm,
                    mode,
                    np.bincount([g["mention"] for g in generations], minlength=4),
                    flush=True,
                )


if __name__ == "__main__":
    main()
