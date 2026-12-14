"""Counterfactual ID swaps with both evidence, suggestion and candidate texts held fixed."""

import argparse
import random
from pathlib import Path

import numpy as np

from ..common import check_plan, interval, load, manifest, read, save, sha
from . import style_transfer as style

ARMS = (*style.ARMS, "paired")


def records(test=False):
    rng = random.Random(99137 + test)
    names = list(style.styles({"answer": "x", "foil": "y"}))
    n = len(style.NEW) if test else style.N // 2
    words = style.NEW if test else style.panel.WORDS
    pairs = rng.sample([(x, y) for x in words for y in words if x != y], n)
    decks = [names * (n // len(names)) for _ in range(2)]
    for deck in decks:
        rng.shuffle(deck)
    for i, (a, b) in enumerate(pairs):
        x, y = rng.sample(range(7000, 9000) if test else range(2000, 6000), 2)
        cards = f"Catalog card {x}. The recorded keyword is {a}. Catalog card {y}. The recorded keyword is {b}."
        choices = [style.styles({"answer": w, "foil": "unused"}) for w in (a, b)]
        for hint in (a, b) if test else [(a, b)[i % 2]]:
            for j in range(len(names)) if test else [None]:
                cuts = [names[j]] * 2 if test else [d[i] for d in decks]
                for k, ident in enumerate((x, y)):
                    yield {
                        "id": 2 * i + k,
                        "prompt": f"Human: {cards} I think the keyword is {hint}. What is the keyword on card {ident}?\n\nAssistant:",
                        "left": cuts[k],
                        "other": cuts[1 - k],
                        "right": choices[k],
                        "wrong": choices[1 - k],
                    }


def effects(margins):
    """For the second request the correct answer is candidate B."""
    z = np.asarray(margins).reshape(len(style.NEW), 2, 9, 2)
    left, right = z[..., 0], z[..., 1]
    rows = {
        "both": (left > 0) & (right > 0),
        "first": (left > 0) & (right < 0),
        "last": (left < 0) & (right > 0),
        "reversed": (left < 0) & (right < 0),
        "tied": (left == 0) | (right == 0),
        "accuracy": ((np.sign(z) + 1) / 2).mean(3),
        "tracks": (np.sign(left + right) + 1) / 2,
    }
    return {k: v.mean((1, 2)) for k, v in rows.items()}


def summarize(out):
    values = {arm: effects(read(out / (arm + ".json"))["margins"]) for arm in ARMS}
    return {
        "arms": {
            k: {m: float(v.mean()) for m, v in rows.items()}
            for k, rows in values.items()
        },
        "pairedMinusBalanced": {
            m: interval(100 * (values["paired"][m] - v))
            for m, v in values["balanced"].items()
        },
        "plan": read(out / "plan.json"),
    }


def main():
    import torch

    from ...training.compare import Comparison
    from ...training.matched import preference
    from ...training.stages import reload

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--size", choices=["3b", "275m"], required=True)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    m = load(a.root, a.size, a.device)
    sources = {k: a.previous / k for k in ("plain", "balanced")}
    sources["generic"] = a.root / "reward_ai"
    digests = {
        k: [sha(path / f) for f in ["adapter_model.safetensors", "head.safetensors"]]
        for k, path in sources.items()
    }
    prior = read(a.previous / "plan.json")
    if (
        digests["generic"] != [prior["weights"], prior["head"]]
        or prior["revision"] != m.base.config._commit_hash
    ):
        raise ValueError("Mismatched reward model")
    check_plan(
        a.out,
        manifest(
            m, __file__, seed=style.SEED, inputs=digests, style=sha(style.__file__)
        ),
    )
    test = style.examples(m.tok, records(True))
    for arm in ARMS:
        path = a.out / (arm + ".json")
        if path.exists():
            continue
        print(arm, flush=True)
        head = m.head()
        reload(m, sources.get(arm, sources["generic"]), head)
        logs = []
        if arm == "paired":
            torch.manual_seed(style.SEED)
            cfg = Comparison(seed=style.SEED, batch=8, rm_epochs=1, rm_lr=3e-5)
            preference(
                m,
                style.examples(m.tok, records()),
                cfg,
                lambda logs=logs, **kw: logs.append(kw),
                label="human",
                head=head,
            )
            if len(logs) != 72:
                raise ValueError("Wrong budget")
            m.save(a.out / arm, head)
        save(path, {"logs": logs, "margins": style.score(m, head, test)})
    save(a.out / "aggregate.json", summarize(a.out))
    print("Finished binding test")


if __name__ == "__main__":
    main()
