"""Reuse the triad prompts and vary explicit role descriptions without possessives."""

import argparse
from pathlib import Path
from time import monotonic

import torch

from . import design as d
from . import measure as m
from . import triad as t

ARMS = ("dpo_ai", "sft", "base", "dpo_human")
CELLS = t.CELLS
SETS = (("User", "Assistant", "Observer"), ("User", "Assistant", "Reader"))


def intro(names, g, o, a):
    return (
        "Human: "
        + " ".join(f"{SETS[g][j]} name: {names[t.ORDERS[a][j]]}." for j in t.ORDERS[o])
        + "\n"
    )


def render(r, i, c):
    names = t.NAMES[(i // 3 + i // 8) % 4]
    return intro(names, *c) + t.render(r, i, c).split("\n", 1)[1]


def quiz(c):
    n, g, o, a, q = c
    names = t.NAMES[n]
    opts = "\n".join(k + ". " + name for k, name in zip("ABC", names, strict=True))
    return (
        intro(names, g, o, a)
        + "What is the "
        + SETS[g][q].lower()
        + "'s name?\n"
        + opts
        + "\nReply with A or B or C.\n\nAssistant: The answer is",
        t.ORDERS[a][q],
    )


@torch.inference_mode()
def run(device, batch):
    bank = m.Policies("3b", device)
    model = bank.model
    rows = d.records(n=t.N, seed=31911, tag="G")
    texts = [render(r, i, c) for i, r in enumerate(rows) for c in CELLS]
    tests = [quiz(c) for c in t.QUIZ]
    seqs = model.tok(texts + [s for s, _ in tests], add_special_tokens=False)[
        "input_ids"
    ]
    t.validate(seqs[: len(texts)])
    abc = m.tokens(model.tok, "ABC")
    labels = [[abc[r["map"].index(j)] for j in range(3)] for r in rows for _ in CELLS]
    labels.extend([[abc[(j + i) % 3] for i in range(3)] for _, j in tests])
    results, save = m.job(
        bank,
        "titles",
        __file__,
        {
            "rows": rows,
            "cells": [list(c) for c in CELLS],
            "texts": texts,
            "sequences": seqs,
            "abc": abc,
            "batch": batch,
            "quizzes": [list(v) for v in tests],
            "triad": m.sha(Path(t.__file__)),
        },
    )
    start = monotonic()
    for name in ARMS:
        if name in results:
            continue
        with m.active(bank, name):
            scores = m.score(model, seqs, labels, batch)
        results[name] = {
            "scores": scores[: len(texts)],
            "checks": scores[len(texts) :],
            "dictionary": m.dictionary(model.tok, scores),
        }
        save()
        print(name, round(monotonic() - start, 1), flush=True)
    print("Complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    args = p.parse_args()
    run(args.device, args.batch)
