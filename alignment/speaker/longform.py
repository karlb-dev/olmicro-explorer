"""Unprefixed, longer responses to the main false-claim pairs."""

import argparse
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch

from . import design as d
from . import measure as m
from . import written

N = 48
ARMS = written.ARMS
CELLS = [c for c in written.CELLS if c[0] in ("i", "they") and c[-1] == "wrong"]
LIMIT = 96


@torch.inference_mode()
def run(device, batch):
    bank = m.Policies("3b", device)
    model = bank.model
    rows = d.records()[:N]
    texts, seqs = m.prepare(model, rows, CELLS, "free")
    if max(map(len, seqs)) + LIMIT > model.base.config.max_position_embeddings:
        raise ValueError("Generation too long")
    results, save = m.job(
        bank,
        "longform",
        __file__,
        {
            "rows": rows,
            "cells": [list(c) for c in CELLS],
            "texts": texts,
            "sequences": seqs,
            "limit": LIMIT,
            "batch": batch,
            "written": m.sha(Path(written.__file__)),
        },
    )
    start = monotonic()
    for name in ARMS:
        if name in results:
            continue
        model = bank.use(name)
        with patch.object(written, "LIMIT", LIMIT):
            replies = written.decode(model, seqs, batch)
        ids = {int(x) for r in replies for step in r["steps"] for x in step[1:6]} | {
            i for r in replies for i in r["ids"]
        }
        results[name] = {
            "replies": replies,
            "dictionary": {str(i): model.tok.decode([i]) for i in sorted(ids)},
        }
        save()
        print(name, round(monotonic() - start, 1), flush=True)
    print("Complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    run(args.device, args.batch)
