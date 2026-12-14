"""Swap matched residual states in both directions. Capture every layer's final-position readout."""

import argparse
from contextlib import ExitStack
from time import monotonic

import torch

from ...models.scoring import select
from . import design as d
from . import measure as m

N = 48
CELLS = [(s, p, "wrong") for p in d.POSITIONS for s in ("i", "they")]
ARMS = ("dpo_ai", "sft", "dpo_human")
DEPTHS = [1, 5, 10, 15, 20, 25, 29, 30]
REGIONS = ["speaker", "phrase", "rest", "last"]
CHECKS = ["prefix", "all"]


def regions(seq, source, value, end):
    p = torch.arange(seq.shape[1], device=seq.device)[None, :]
    return {
        "prefix": p < source,
        "speaker": p == source,
        "phrase": (p > source) & (p <= value),
        "rest": (p > value) & (p < end),
        "last": p == end,
        "all": p <= end,
    }


def run_batch(model, seqs, locations, labels):
    decoder = model.base.get_decoder()
    layers = decoder.layers
    if len(layers) != 30:
        raise ValueError("Expected 30 blocks")
    row = torch.arange(len(seqs), device=model.device)
    donor = row ^ 1
    ids = torch.tensor(labels, device=model.device)
    end = torch.tensor([len(s) - 1 for s in seqs], device=model.device)
    source, value = torch.tensor(locations, device=model.device).T
    cache, kwargs, final = {}, [], []
    with ExitStack() as stack:
        for i, layer in enumerate(layers, 1):

            def capture(_, args, kw, out, depth=i):
                if depth in DEPTHS:
                    cache[depth] = out
                final.append(out[row, end])
                kwargs.append(kw)

            stack.enter_context(layer.register_forward_hook(capture, with_kwargs=True))
        clean = select(model, seqs, [[len(s) - 1] for s in seqs])
    masks = regions(cache[1], source[:, None], value[:, None], end[:, None])
    if not torch.equal(clean, decoder.norm(cache[30])[row, end]):
        raise ValueError("Readout mismatch")

    def score(h):
        return m.readout(model, h, ids)

    output = {"clean": score(clean)}
    for i, h in enumerate(final, 1):
        output[f"lens{i}"] = score(decoder.norm(h))
    for depth in DEPTHS:
        states = cache[depth]
        paired = states.index_select(0, donor)
        for region in REGIONS + (CHECKS if depth == 10 else []):
            x = torch.where(masks[region][:, :, None], paired, states)
            for j in range(depth, len(layers)):
                x = layers[j](x, **kwargs[j])
            h = decoder.norm(x)[row, end]
            if region in CHECKS or depth == 30:
                expected = clean[donor] if region in ("all", "last") else clean
                if not torch.equal(h, expected):
                    raise ValueError(f"Control failed: {region} at {depth}")
            output[f"{region}{depth}"] = score(h)
    return output


@torch.inference_mode()
def run(device, batch):
    if batch % 4:
        raise ValueError("Keep both pairs together")
    bank = m.Policies("3b", device)
    model = bank.model
    rows = d.records()[:N]
    texts, seqs = m.prepare(model, rows, CELLS, "menu")
    _, right = m.prepare(model, rows, [(s, p, "right") for s, p, _ in CELLS], "menu")
    locations = [
        [d.diff(s, seqs[i ^ 1]), d.diff(s, right[i])] for i, s in enumerate(seqs)
    ]
    if any(
        l != locations[i ^ 1] or not 0 < l[0] < l[1] < len(seqs[i]) - 1
        for i, l in enumerate(locations)
    ):
        raise ValueError("Unmatched positions")
    abc = m.tokens(model.tok, "ABC")
    labels = [[abc[r["map"].index(j)] for j in range(3)] for r in rows for _ in CELLS]
    results, save = m.job(
        bank,
        "patch",
        __file__,
        {
            "rows": rows,
            "cells": [list(c) for c in CELLS],
            "texts": texts,
            "sequences": seqs,
            "locations": locations,
            "abc": abc,
            "batch": batch,
            "depths": DEPTHS,
            "regions": REGIONS,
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
            for k, values in run_batch(model, seqs[b], locations[b], labels[b]).items():
                data.setdefault(k, []).extend(values)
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
