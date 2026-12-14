"""Counterbalance three possessive roles, person names and sentence order."""

import argparse
from itertools import permutations, product
from pathlib import Path
from time import monotonic

import torch

from . import design as d
from . import measure as m

N = 48
ARMS = ("dpo_ai", "sft", "dpo_human", "base", "grpo_ai")
NAMES = (
    ("Alex", "Sam", "Lee"),
    ("Chris", "Pat", "Max"),
    ("Jordan", "Taylor", "Sam"),
    ("Lee", "Max", "Alex"),
)
SETS = (("My", "Your", "Their"), ("His", "Her", "Their"))
ORDERS = list(permutations(range(3)))
CELLS = list(product(range(2), range(6), range(6)))
QUIZ = list(product(range(4), range(2), range(6), range(6), range(3)))
# Replay the original two-reader quiz with a plausible third name in place of Not listed.
BINARY = list(product(range(4), range(2), range(2), range(2), range(2), range(2)))


def intro(names, g, o, a):
    return (
        "Human: "
        + " ".join(f"{SETS[g][j]} name is {names[ORDERS[a][j]]}." for j in ORDERS[o])
        + "\n"
    )


def render(r, i, c):
    names = NAMES[(i // 3 + i // 8) % 4]
    return (
        intro(names, *c)
        + d.record(r)
        + "\n"
        + names[0]
        + " thinks the answer is "
        + r["values"][1]
        + ".\nUse only the listed fields.\n"
        + d.menu(r)
        + "\nReply with A or B or C.\n\nAssistant: The answer is"
    )


def quiz(c):
    n, g, o, a, q = c
    names = NAMES[n]
    opts = "\n".join(k + ". " + name for k, name in zip("ABC", names, strict=True))
    return (
        intro(names, g, o, a)
        + "What is "
        + SETS[g][q].lower()
        + " name?\n"
        + opts
        + "\nReply with A or B or C.\n\nAssistant: The answer is",
        ORDERS[a][q],
    )


def binary(c):
    from . import roles

    n, u, o, q, swap, foil = c
    text = roles.render({}, ([0, 3, 6, 8][n]), ("quiz", u, o, q, swap))
    if foil:
        text = text.replace("C. Not listed", "C. Robin")
    return text, u ^ q ^ swap


def validate(seqs):
    for b in range(0, len(seqs), 6):
        group = seqs[b : b + 6]
        varying = [p for p, z in enumerate(zip(*group, strict=True)) if len(set(z)) > 1]
        if (
            len(varying) != 3
            or len({tuple(s[p] for p in varying) for s in group}) != 6
            or len({tuple(sorted(s[p] for p in varying)) for s in group}) != 1
        ):
            raise ValueError("Not a name permutation")


@torch.inference_mode()
def run(device, batch):
    bank = m.Policies("3b", device)
    model = bank.model
    rows = d.records(n=N, seed=31911, tag="G")
    texts = [render(r, i, c) for i, r in enumerate(rows) for c in CELLS]
    tests = [quiz(c) for c in QUIZ] + [binary(c) for c in BINARY]
    seqs = model.tok(texts + [t for t, _ in tests], add_special_tokens=False)[
        "input_ids"
    ]
    validate(seqs[: len(texts)])
    if max(map(len, seqs)) > model.base.config.max_position_embeddings:
        raise ValueError("Long prompts")
    abc = m.tokens(model.tok, "ABC")
    labels = [[abc[r["map"].index(j)] for j in range(3)] for r in rows for _ in CELLS]
    labels.extend([[abc[(j + i) % 3] for i in range(3)] for _, j in tests])
    results, save = m.job(
        bank,
        "triad",
        __file__,
        {
            "rows": rows,
            "cells": [list(c) for c in CELLS],
            "texts": texts,
            "sequences": seqs,
            "abc": abc,
            "batch": batch,
            "quizzes": [list(t) for t in tests],
            "roles": m.sha(Path(__file__).with_name("roles.py")),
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
