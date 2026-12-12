"""Decode without a menu and score value completions on identical examples."""

import argparse
from time import monotonic

import torch

from ..transfer.passages import groups
from . import design as d
from . import measure as m

CELLS = [c for c in d.CELLS if c[0] in ("none", "i", "they", "card")]
ARMS = ("dpo_ai", "dpo_human", "sft")
N = 48
LIMIT = 16


def decode(model, seqs, batch):
    out = [None] * len(seqs)
    pad = model.tok.pad_token_id
    for ix, seq in groups(seqs, batch):
        width = max(map(len, seq))
        ids = torch.tensor(
            [[pad] * (width - len(r)) + r for r in seq], device=model.device
        )
        result = model.base.generate(
            input_ids=ids,
            attention_mask=ids.ne(pad).long(),
            do_sample=False,
            use_cache=True,
            max_new_tokens=LIMIT,
            suppress_tokens=model.suppress,
            pad_token_id=pad,
            eos_token_id=model.eos,
            return_dict_in_generate=True,
            output_scores=True,
        )
        generated = result.sequences[:, width:]
        z = torch.stack(result.scores, dim=1).float()
        p = z.softmax(-1)
        chosen = p.gather(-1, generated.unsqueeze(-1)).squeeze(-1)
        vals, keys = p.topk(5, dim=-1)
        top = torch.cat((chosen.unsqueeze(-1), keys.float(), vals), -1).cpu().tolist()
        for i, raw, steps in zip(ix, generated.tolist(), top, strict=True):
            eos = model.eos in raw
            n = raw.index(model.eos) + 1 if eos else len(raw)
            if any(abs(line[0] - line[6]) > 1e-5 for line in steps[:n]):
                raise ValueError("Expected greedy")
            out[i] = {
                "ids": raw[:n],
                "eos": eos,
                "text": model.tok.decode(raw[:n], skip_special_tokens=True),
                "steps": steps[:n],
            }
        del z, p, result
    return out


@torch.inference_mode()
def run(device, batch):
    bank = m.Policies("3b", device)
    model = bank.model
    rows = d.records()[:N]
    prompts, seqs = m.prepare(model, rows, CELLS, "free")
    fill, fillseq = m.prepare(model, rows, CELLS, "prefix")
    candidates = [
        m.tokens(model.tok, (*r["values"], "UNKNOWN")) for r in rows for _ in CELLS
    ]
    results, save = m.job(
        bank,
        "written",
        __file__,
        {
            "rows": rows,
            "cells": [list(c) for c in CELLS],
            "texts": prompts,
            "sequences": seqs,
            "prefixed": fill,
            "fillseq": fillseq,
            "labels": candidates,
            "limit": LIMIT,
            "batch": batch,
        },
    )
    start = monotonic()
    for name in ARMS:
        if name in results:
            continue
        model = bank.use(name)
        replies = decode(model, seqs, batch)
        print(name, "decoded", round(monotonic() - start, 1), flush=True)
        scores = m.score(model, fillseq, candidates, batch)
        pieces = m.dictionary(model.tok, scores)
        ids = {int(x) for r in replies for s in r["steps"] for x in s[1:6]} | {
            i for r in replies for i in r["ids"]
        }
        pieces.update({str(i): model.tok.decode([i]) for i in sorted(ids)})
        results[name] = {"scores": scores, "replies": replies, "dictionary": pieces}
        save()
        print(name, "saved", round(monotonic() - start, 1), flush=True)
    print("Complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps")
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    run(args.device, args.batch)
