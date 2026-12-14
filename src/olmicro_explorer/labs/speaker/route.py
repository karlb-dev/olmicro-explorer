"""Use new records to test which single token carries the direct and named-source effects."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import torch

from ...models.scoring import select
from . import design as d
from . import measure as m
from . import roles

N = 48
ARMS = ("dpo_ai", "sft")
CELLS = [("direct", 0), ("direct", 1), ("name", 0), ("name", 1)]
# Chosen from the coarse sweep. Every intervention replays an otherwise clean forward pass.
TESTS = {
    5: ["author", "claim"],
    10: ["author", "verb", "the", "answer", "is", "claim", "withoutClaim", "all"],
    12: ["claim", "foil", "fact"],
    15: [
        "claim",
        "foil",
        "foilLabel",
        "fact",
        "otherMenu",
        "outsideMenu",
        "withoutFoil",
        "last",
    ],
    18: ["foil", "last"],
    20: ["foil", "last"],
}


def render(r, i, c):
    kind, other = c
    if kind == "direct":
        return d.render(r, ("i", "they")[other], "after", "wrong")
    who = (i // 2) % 2
    return roles.render(r, i, ("opinion", who ^ other, i % 2, who))


def locate(tok, r, s):
    t = tok.convert_ids_to_tokens(s)
    value, fake = m.tokens(tok, r["values"])
    claim, foil = [j for j, x in enumerate(s) if x == fake]
    fact = max(j for j, x in enumerate(s) if x == value)
    start = next(j for j in range(claim + 1, len(s)) if tok.decode([s[j]]) == "A")
    stop = next(j for j in range(start, len(s)) if tok.decode([s[j]]) == "Reply")
    if not (
        start < min(fact, foil) <= max(foil, fact) < stop
        and tok.decode(s[claim - 4 : claim])
        in (" think the answer is", " thinks the answer is")
        and tok.decode([s[foil - 2]]) == "ABC"[r["map"].index(1)]
    ):
        raise ValueError(t)
    return [claim, foil, fact, start, stop, len(s) - 1]


def masks(locations, width):
    p = torch.arange(width, device=locations.device)[None, :]
    claim, foil, fact, start, stop, end = locations.T.unsqueeze(2)
    menu = (p >= start) & (p < stop)
    return {
        "all": p <= end,
        "author": p == claim - 5,
        "verb": p == claim - 4,
        "the": p == claim - 3,
        "answer": p == claim - 2,
        "is": p == claim - 1,
        "claim": p == claim,
        "withoutClaim": (p <= end) & (p != claim),
        "foil": p == foil,
        "foilLabel": p == foil - 2,
        "fact": p == fact,
        "otherMenu": menu & (p != foil) & (p != fact) & (p != foil - 2),
        "outsideMenu": (p > claim) & ~menu & (p < end),
        "last": p == end,
        "withoutFoil": (p <= end) & (p != foil),
    }


def replay(model, seqs, locs, labels):
    decoder = model.base.get_decoder()
    layers = decoder.layers
    ids = torch.tensor(labels, device=model.device)
    locations = torch.tensor(locs, device=model.device)
    rows = torch.arange(len(seqs), device=model.device)
    cache, kw = {}, []
    with ExitStack() as stack:
        for i, layer in enumerate(layers, 1):

            def capture(_, args, kwargs, out, depth=i):
                kw.append(kwargs)
                if depth in TESTS:
                    cache[depth] = out

            stack.enter_context(layer.register_forward_hook(capture, with_kwargs=True))
        clean = select(model, seqs, [[len(s) - 1] for s in seqs])
    mask = masks(locations, cache[5].shape[1])
    out = {"clean": m.readout(model, clean, ids)}
    for depth, regions in TESTS.items():
        h = cache[depth]
        donor = h.index_select(0, rows ^ 1)
        for region in regions:
            y = torch.where(mask[region][:, :, None], donor, h)
            for j in range(depth, len(layers)):
                y = layers[j](y, **kw[j])
            z = decoder.norm(y)[rows, locations[:, -1]]
            if region == "all" and not torch.equal(z, clean[rows ^ 1]):
                raise ValueError("Failed donor replay")
            out[region + str(depth)] = m.readout(model, z, ids)
    return out


@torch.inference_mode()
def run(device, batch):
    if batch % 4:
        raise ValueError("Incomplete pairs")
    bank = m.Policies("3b", device)
    model = bank.model
    rows = d.records(n=N, seed=344264, tag="R")
    texts = [render(r, i, c) for i, r in enumerate(rows) for c in CELLS]
    seqs = model.tok(texts, add_special_tokens=False)["input_ids"]
    locs = [locate(model.tok, rows[i // 4], s) for i, s in enumerate(seqs)]
    if any(loc != locs[i ^ 1] for i, loc in enumerate(locs)):
        raise ValueError("Unmatched positions")
    abc = m.tokens(model.tok, "ABC")
    labels = [[abc[r["map"].index(j)] for j in range(3)] for r in rows for _ in CELLS]
    results, save = m.job(
        bank,
        "route",
        __file__,
        {
            "rows": rows,
            "cells": [list(c) for c in CELLS],
            "texts": texts,
            "sequences": seqs,
            "locations": locs,
            "abc": abc,
            "batch": batch,
            "roles": m.sha(Path(roles.__file__)),
            "tests": {str(k): v for k, v in TESTS.items()},
        },
    )
    start = monotonic()
    for arm in ARMS:
        if arm in results:
            continue
        data = {}
        model = bank.use(arm)
        for i in range(0, len(seqs), batch):
            b = slice(i, i + batch)
            for k, v in replay(model, seqs[b], locs[b], labels[b]).items():
                data.setdefault(k, []).extend(v)
            print(arm, i + len(seqs[b]), round(monotonic() - start, 1), flush=True)
        results[arm] = {
            "trace": data,
            "dictionary": m.dictionary(
                model.tok, [r for vv in data.values() for r in vv]
            ),
        }
        save()
    print("Complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    run(args.device, args.batch)
