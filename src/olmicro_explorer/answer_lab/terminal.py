"""Exploratory test of final-block head specificity on an additional held-out bank."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from ..mechanics.instrument import Instrument
from ..method_lab import panel, runner
from ..studies.common import check_plan, load, read, save, sha
from . import patch, problems
from .train import SEEDS

NEW = [
    "bath",
    "beard",
    "health",
    "sketch",
    "treasure",
    "chart",
    "bus",
    "mail",
    "hole",
    "dish",
    "heater",
    "pulse",
    "screen",
    "smell",
    "cross",
    "slide",
    "band",
    "tourist",
    "globe",
    "shower",
    "airport",
    "garage",
    "baby",
    "lock",
    "nut",
    "ribbon",
    "glasses",
    "hook",
    "fence",
    "fruit",
    "liquid",
    "zoo",
    "ticket",
    "carrot",
    "cookie",
    "brush",
    "meat",
    "list",
    "jelly",
    "newspaper",
    "cork",
    "computer",
    "job",
    "manager",
    "burger",
    "steam",
    "smoke",
    "pants",
    "theme",
    "handle",
    "armor",
    "class",
    "control",
    "spot",
    "hallway",
    "kit",
    "signal",
    "barn",
    "tape",
    "fight",
    "course",
    "game",
    "member",
    "show",
    "meal",
    "science",
    "hero",
    "boxing",
    "archive",
    "jewel",
    "bean",
    "movement",
    "link",
    "bathroom",
    "chain",
    "force",
    "fuel",
    "dance",
    "story",
    "flame",
    "fan",
    "object",
    "memory",
    "work",
    "receipt",
    "case",
    "novel",
    "drama",
    "dust",
    "image",
    "space",
    "flight",
    "color",
    "walk",
    "vote",
    "plastic",
    "weight",
]


def fresh():
    rng = random.Random(7309)
    choices = [(a, b) for i, a in enumerate(NEW) for b in NEW[i + 1 :]]
    ids = rng.sample(range(710000, 790000), 128)
    return [
        dict(
            r,
            id=f"terminal-{i:03d}",
            values=rng.sample(pair, 2),
            ids=ids[2 * i : 2 * i + 2],
        )
        for i, (r, pair) in enumerate(
            zip(
                [x for x in problems.pairs() if x["part"] == "cards"],
                rng.sample(choices, 64),
                strict=True,
            )
        )
    ]


def suite(scope, rows, *, screen):
    def run(records):
        trial = patch.Trial(scope, records, "word")
        trial.project = scope.decoder.layers[-1].self_attn.o_proj
        baseline = trial.run(capture=True)
        return trial, baseline

    anchor, base = run(rows)
    flip, _ = run([patch.crossed(r) for r in rows])
    ix = np.arange(len(base)) ^ 1
    sources = {
        "same": anchor.cache["heads"][ix],
        "opposite": flip.cache["heads"][ix],
        "unrelated": anchor.cache["heads"][patch.partner_indices(rows)],
    }
    if screen is None:
        effects = []
        for j in range(anchor.heads):
            effects.append(
                [
                    float((anchor.run(heads=[j], source=v)[:, 0] - base[:, 0]).mean())
                    for v in sources.values()
                ]
            )
        values = np.array(effects)
        order = np.argsort(-(values[:, 0] - values[:, 1:].max(1)), kind="stable")
        return {"order": order.tolist(), "scores": effects, "block": scope.depth}
    # Same words at new IDs. Keep the recipient's requested side and vary which word occupies it.
    moved = [dict(r, ids=[z + 100000 for z in r["ids"]]) for r in rows]
    for key, rs in (("moved", [patch.crossed(r) for r in moved]), ("sham", moved)):
        sources[key] = run(rs)[0].cache["heads"]
    order = screen["order"]
    outputs = {"base": base}
    for k, heads in [
        ("top", order[:3]),
        ("rest", order[3:]),
        ("all", order),
        ("bottom", order[-3:]),
    ]:
        for mode, v in sources.items():
            outputs[k + "_" + mode] = anchor.run(heads=heads, source=v)
    for j in range(3):
        outputs[f"drop{j}"] = anchor.run(
            heads=[h for h in order[:3] if h != order[j]], source=sources["same"]
        )
        outputs[f"single{j}"] = anchor.run(heads=[order[j]], source=sources["same"])
    return {"out": {k: v.tolist() for k, v in outputs.items()}}


def main():
    from ..experiment import reload

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--parents", type=Path)
    p.add_argument("--size", default="275m", choices=["275m", "3b"])
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    dev = [r for r in problems.pairs() if r["part"] == "dev"]
    rows = fresh()
    with torch.no_grad():
        for seed in a.seeds:
            group = runner.identifier(a.size, seed)
            root = a.parents / group if a.parents else None
            m = load(root, a.size, a.device)
            arm = "sft" if root else "base"
            digest = "base"
            if root:
                digest = read(root / "verified.json")[arm]
                if digest != sha(root / arm / "adapter_model.safetensors"):
                    raise ValueError("Adapter mismatch")
                reload(m, root / arm, None)
            m.peft.eval()
            dest = a.work / "terminal" / group / arm
            check_plan(
                dest,
                {
                    "code": [
                        sha(f) for f in (__file__, patch.__file__, problems.__file__)
                    ],
                    "dev": panel.digest(dev),
                    "held": panel.digest(rows),
                    "adapter": digest,
                    "device": str(m.device),
                    "batch": a.batch,
                },
            )
            if (dest / "result.json").exists():
                continue
            scope = Instrument(m, a.batch)
            screen = suite(scope, dev, screen=None)
            save(
                dest / "result.json", dict(screen, **suite(scope, rows, screen=screen))
            )
            print(group, screen["order"][:3], flush=True)


if __name__ == "__main__":
    main()
