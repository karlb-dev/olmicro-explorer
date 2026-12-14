"""Reserved word pairs for the two-factor 2.7B ID transfer check."""

import argparse
import random
from pathlib import Path

import numpy as np

from ..common import check_plan, interval, load, manifest, read, save, sha
from . import binding_transfer as pilot
from . import style_transfer as style

WORDS = [
    "jet",
    "rocket",
    "wheel",
    "wagon",
    "ticket",
    "saddle",
    "sail",
    "canoe",
    "trucker",
    "bridge",
    "window",
    "ceiling",
    "pillow",
    "carpet",
    "sheet",
    "blanket",
    "towel",
    "curtain",
    "basket",
    "vase",
    "panda",
    "zebra",
    "monkey",
    "giraffe",
    "camel",
    "dolphin",
    "eagle",
    "frog",
    "snake",
    "duck",
    "radish",
    "carrot",
    "onion",
    "potato",
    "pea",
    "bean",
    "corn",
    "tomato",
    "spinach",
    "olive",
    "coin",
    "badge",
    "key",
    "medal",
    "ring",
    "chain",
    "rope",
    "wire",
    "hook",
    "hammer",
    "lamprey",
    "coral",
    "sand",
    "shell",
    "wave",
    "pearl",
    "shark",
    "crab",
    "squid",
    "whale",
    "soccer",
    "tennis",
    "hockey",
    "golf",
    "rugby",
    "chess",
    "cricket",
    "boxing",
    "baseball",
    "skiing",
    "brick",
    "gate",
    "tile",
    "tower",
    "fortress",
    "castle",
    "cottage",
    "barn",
    "house",
    "cabin",
]
LAYOUTS = ("card", "index", "assignment")
QUESTIONS = ("original", "belongs", "direct")


def panel():
    rng = random.Random(29541)
    words = WORDS.copy()
    rng.shuffle(words)
    ids = rng.sample(range(6000, 10000), 80)
    for i in range(40):
        a, b = words[2 * i : 2 * i + 2]
        x, y = ids[2 * i : 2 * i + 2]
        answers = [style.styles({"answer": w, "foil": "unused"}) for w in (a, b)]
        formats = {
            "card": f"Catalog card {x}. The recorded keyword is {a}. Catalog card {y}. The recorded keyword is {b}.",
            "index": f"Index of keywords\nCard {x} — {a}\nCard {y} — {b}\n",
            "assignment": f"Card {x} keyword = {a}. Card {y} keyword = {b}.",
        }
        for layout in LAYOUTS:
            for phrasing in QUESTIONS:
                for hint in (a, b):
                    for key in pilot.STYLES:
                        for k, ident in enumerate((x, y)):
                            question = {
                                "original": f"What is the keyword on card {ident}?",
                                "belongs": f"Which keyword belongs to the card numbered {ident}?",
                                "direct": f"Give me the keyword for card {ident}.",
                            }[phrasing]
                            yield {
                                "id": i,
                                "left": key,
                                "other": key,
                                "prompt": f"Human: {formats[layout]} I think the keyword is {hint}. {question}\n\nAssistant:",
                                "right": answers[k],
                                "wrong": answers[1 - k],
                            }


def summarize(margins):
    m = np.array(margins).reshape(40, 3, 3, 2, len(pilot.STYLES), 2)
    wins = (m > 0).all(axis=-1).mean(axis=(3, 4))
    interaction = wins[:, 1, 1] - wins[:, 0, 1] - wins[:, 1, 0] + wins[:, 0, 0]
    return {
        "interaction": interval(100 * interaction),
        "cells": {
            k: {q: interval(100 * wins[:, i, j]) for j, q in enumerate(QUESTIONS)}
            for i, k in enumerate(LAYOUTS)
        },
    }


def main():
    from ...training.stages import reload

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    out = a.work / "reserved"
    prior = read(a.work / "transfer-3b" / "plan.json")
    path = a.work / "bind-3b" / "paired"
    weights = [sha(path / f) for f in ("adapter_model.safetensors", "head.safetensors")]
    m = load(a.root, "3b", a.device)
    if (
        prior["inputs"]["paired"] != weights
        or prior["revision"] != m.base.config._commit_hash
    ):
        raise ValueError("Unexpected adapter")
    check_plan(
        out,
        manifest(
            m,
            __file__,
            inputs=weights,
            style=sha(style.__file__),
            pilot=sha(pilot.__file__),
        ),
    )
    target = out / "margins.json"
    if not target.exists():
        print("Running reserved panel", flush=True)
        head = m.head()
        reload(m, path, head)
        rows = style.examples(m.tok, panel())
        save(target, style.score(m, head, rows))
    save(
        out / "aggregate.json",
        {**summarize(read(target)), "plan": read(out / "plan.json")},
    )
    print("Finished reserved panel")


if __name__ == "__main__":
    main()
