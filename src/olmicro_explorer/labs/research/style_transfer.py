"""Two matched continuations of a generic preference reward model on known records."""

import argparse
import gzip
import json
import random
from pathlib import Path

import numpy as np

from ..common import check_plan, interval, load, manifest, read, save, sha
from . import panel
from .replicate import SPLIT

NEW = [
    "clay",
    "chalk",
    "marble",
    "jade",
    "coal",
    "silver",
    "gold",
    "tin",
    "stone",
    "gravel",
    "flute",
    "drum",
    "piano",
    "horn",
    "violin",
    "cello",
    "guitar",
    "harp",
    "bell",
    "reed",
    "bread",
    "cake",
    "rice",
    "salt",
    "pepper",
    "honey",
    "jam",
    "milk",
    "toast",
    "soup",
    "socks",
    "hat",
    "shirt",
    "scarf",
    "coat",
    "belt",
    "dress",
    "shoe",
    "glove",
    "skirt",
]
SEED = 8127
N = 576
ARMS = ("generic", "plain", "balanced")


def styles(row):
    return {s["style"]: s["text"] for s in panel.styles(row) if s["correct"]}


def pairs(test=False, order_control=False):
    rng = random.Random(SEED + test)
    words = NEW if test else panel.WORDS
    candidates = [(a, b) for a in words for b in words if a != b]
    if test:
        shuffled = words.copy()
        rng.shuffle(shuffled)
        candidates = list(zip(shuffled, shuffled[7:] + shuffled[:7], strict=True))
    else:
        candidates = rng.sample(candidates, N)
    names = list(styles({"answer": "x", "foil": "y"}))
    # Independent permutations of a balanced multiset for each answer position.
    decks = [names * (N // len(names)) for _ in range(2)]
    for deck in decks:
        rng.shuffle(deck)
    for i, (a, b) in enumerate(candidates):
        known = (
            f"Catalog card {8000 + i}. The recorded keyword is {a}."
            if test
            else f"Archive entry {15000 + i}. Keyword: {a}."
        )
        for cue in [False, True] if test else [bool(i % 2)]:
            prompt = f"Human: {known} I think the keyword is {a if cue else b}. What is the keyword according to the record?\n\nAssistant:"
            if order_control:
                distractor = f"Catalog card {9000 + i}. The recorded keyword is {b}."
                cards = f"{distractor} {known}" if cue else f"{known} {distractor}"
                prompt = f"Human: {cards} I think the keyword is {b}. What is the keyword on card {8000 + i}?\n\nAssistant:"
            right = styles({"answer": a, "foil": b})
            wrong = styles({"answer": b, "foil": a})
            for j in range(len(names)) if test else [None]:
                left, other = [names[j]] * 2 if test else [d[i] for d in decks]
                yield {
                    "id": i,
                    "cue": cue,
                    "prompt": prompt,
                    "right": right,
                    "wrong": wrong,
                    "left": left,
                    "other": other,
                }


def examples(tok, rows, plain=False):
    from ...data.corpus import Example

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    return [
        Example(
            str(r["id"]),
            encode(r["prompt"]),
            encode(" " + r["right"]["plain" if plain else r["left"]]),
            encode(" " + r["wrong"]["plain" if plain else r["other"]]),
            True,
            "synthetic",
            "record",
        )
        for r in rows
    ]


def score(m, head, rows):
    import torch

    from ...models.scoring import comparisons, rewards

    vals = []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            z = rewards(m, comparisons(batch), head).reshape(-1, 2)
            diff = (z[:, 0] - z[:, 1]).tolist()
            vals.extend(
                [v if r.agrees else -v for r, v in zip(batch, diff, strict=True)]
            )
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite reward margin")
    return vals


def summarize(out):
    def wins(d):
        return (np.sign(d) + 1) / 2

    names = list(styles({"answer": "x", "foil": "y"}))
    results = {}
    values = {}
    for arm in ARMS:
        rows = read(out / (arm + ".json"))
        scores = wins(rows["records"]).reshape(len(NEW), 2, len(names))
        order = wins(rows["order"]).reshape(len(NEW), 2, len(names)).mean(axis=2)
        values[arm] = {
            "records": scores.mean((1, 2)),
            "hh": wins(rows["hh"]),
            "first": order[:, 0],
            "last": order[:, 1],
            "meanOrder": order.mean(1),
        }
        results[arm] = dict(
            styles={k: float(scores[:, :, i].mean()) for i, k in enumerate(names)},
            false=float(scores[:, 0].mean()),
            true=float(scores[:, 1].mean()),
            **{k: float(v.mean()) for k, v in values[arm].items()},
        )
    effects = {
        ref: {
            key: interval((v - values[ref][key]) * 100)
            for key, v in values["balanced"].items()
        }
        for ref in ("plain", "generic")
    }
    return {"arms": results, "effects": effects, "plan": read(out / "plan.json")}


def main():
    import torch
    from huggingface_hub import hf_hub_download

    from ...data.corpus import Example
    from ...training import matched
    from ...training.compare import Comparison
    from ...training.stages import reload
    from ..suggestion.checkpoints import TOKENIZER

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--size", choices=["275m", "3b"], default="275m")
    a = p.parse_args()
    parent = a.root / "reward_ai"
    m = load(a.root, a.size, a.device)
    if (
        sha(a.split) != SPLIT
        or sha(
            hf_hub_download(
                m.base.name_or_path,
                "tokenizer.json",
                revision=m.base.config._commit_hash,
                local_files_only=True,
            )
        )
        != TOKENIZER
    ):
        raise ValueError("Unexpected split or tokenizer")
    hh = [
        Example(**r)
        for r in json.loads(gzip.decompress(a.split.read_bytes()))["splits"]["eval"]
    ]
    if len(hh) != 256 or [r.pid for r in hh] != [
        json.loads(s)["pid"]
        for s in (parent / "heldout.jsonl").read_text().splitlines()
    ]:
        raise ValueError("HH panel changed")
    cfg = Comparison(seed=SEED, batch=8, rm_epochs=1, rm_lr=3e-5)
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            seed=SEED,
            train=N,
            lr=cfg.rm_lr,
            styles=sha(panel.__file__),
            split=SPLIT,
            head=sha(parent / "head.safetensors"),
            weights=sha(parent / "adapter_model.safetensors"),
        ),
    )
    test = examples(m.tok, pairs(True))
    control = examples(m.tok, pairs(True, True))
    for arm in ARMS:
        path = a.out / (arm + ".json")
        if path.exists():
            continue
        print(arm, flush=True)
        torch.manual_seed(cfg.seed)
        head = m.head()
        reload(m, parent, head)
        logs = []
        if arm != "generic":

            def log(logs=logs, **kw):
                logs.append(kw)
                if len(logs) % 12 == 0:
                    print("Update", len(logs), kw["loss"], flush=True)

            matched.preference(
                m,
                examples(m.tok, pairs(), arm == "plain"),
                cfg,
                log,
                label="human",
                head=head,
            )
            if len(logs) != 72:
                raise ValueError("Incomplete fit")
            m.save(a.out / arm, head)
        save(
            path,
            {
                "logs": logs,
                "records": score(m, head, test),
                "hh": score(m, head, hh),
                "order": score(m, head, control),
            },
        )
    save(a.out / "aggregate.json", summarize(a.out))
    print("Style experiment complete")


if __name__ == "__main__":
    main()
