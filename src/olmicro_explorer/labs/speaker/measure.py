"""Capture source, content and raw top-token scores. Run on one cached backbone."""

import argparse
import os
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import torch

from ...files import read_gz, write_gz
from ...models.policies import POLICIES, Policies
from ...models.scoring import select
from ...runtime.store import copy, sha
from ..transfer.passages import groups
from . import design as d


def active(bank, k):
    return (
        bank.model.peft.disable_adapter() if k == "base" else nullcontext(bank.use(k))
    )


def job(bank, name, src, extra):
    folder = bank.root / "speaker"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".json.gz")
    meta = {
        "study": sha(Path(src)),
        "design": sha(Path(d.__file__)),
        "common": sha(Path(__file__)),
        "revision": bank.manifest["revision"],
        "weights": {
            k: sha(bank.root / k / "adapter_model.safetensors") for k in POLICIES
        },
        "device": str(bank.model.device),
        "dtype": str(bank.model.base.dtype),
        **extra,
    }
    obj = read_gz(path) if path.exists() else {"meta": meta, "results": {}}
    if obj["meta"] != meta:
        raise ValueError("Different model, inputs or code")

    def save():
        write_gz(path, obj)
        if os.environ.get("OLMICRO_SPEAKER"):
            copy(
                path,
                Path(os.environ["OLMICRO_SPEAKER"])
                / bank.manifest["model"].split("/")[-1]
                / path.name,
                sha(path),
            )

    return obj["results"], save


def prepare(model, rows, cells, mode):
    texts = [d.render(r, *c, mode=mode) for r in rows for c in cells]
    seq = model.tok(texts, add_special_tokens=False)["input_ids"]
    for i in range(len(rows)):
        d.validate(seq[i * len(cells) : (i + 1) * len(cells)], cells)
    if max(map(len, seq)) + 24 > model.base.config.max_position_embeddings:
        raise ValueError("Too long")
    return texts, seq


def tokens(tok, names):
    ids = tok([" " + word for word in names], add_special_tokens=False)["input_ids"]
    if any(len(item) != 1 for item in ids) or len({x[0] for x in ids}) != len(ids):
        raise ValueError(names)
    return [item[0] for item in ids]


def readout(model, h, ids, top=5):
    z = model.base.get_output_embeddings()(h).float()
    z.index_fill_(-1, model.invalid, -torch.inf)
    lp = z.log_softmax(-1)
    logits = lp.gather(1, ids)
    vals, indices = lp.topk(top, dim=-1)
    greedy = torch.where(
        z.argmax(1)[:, None] == ids, torch.arange(3, device=z.device), -1
    ).amax(1)
    entropy = -(lp.nan_to_num() * lp.exp()).sum(-1)
    result = torch.cat(
        (
            logits.softmax(-1),
            logits.logsumexp(1).exp()[:, None],
            greedy[:, None],
            entropy[:, None],
            logits,
            indices.float(),
            vals.exp(),
        ),
        dim=1,
    )
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite outputs")
    return result.cpu().tolist()


def score(model, seqs, labels, batch):
    out = [None] * len(seqs)
    ids = torch.tensor(labels, device=model.device, dtype=torch.long)
    for ix, g in groups(seqs, batch):
        h = select(model, g, [[len(s) - 1] for s in g])
        for i, row in zip(ix, readout(model, h, ids[ix]), strict=True):
            out[i] = row
    return out


def dictionary(tok, values):
    return {
        str(i): tok.decode([i])
        for i in sorted({int(x) for row in values for x in row[9:14]})
    }


@torch.inference_mode()
def run(size, device, batch):
    start = monotonic()
    bank = Policies(size, device)
    model = bank.model
    rows = d.records()
    texts, seqs = prepare(model, rows, d.CELLS, "menu")
    abc = tokens(model.tok, "ABC")
    labels = [[abc[r["map"].index(j)] for j in range(3)] for r in rows for _ in d.CELLS]
    results, save = job(
        bank,
        "matrix",
        __file__,
        {
            "rows": rows,
            "cells": [list(c) for c in d.CELLS],
            "texts": texts,
            "sequences": seqs,
            "abc": abc,
            "batch": batch,
        },
    )
    print(size, len(rows), len(seqs), "prompts per arm", flush=True)
    for name in d.ARMS:
        if name in results:
            continue
        with active(bank, name):
            data = score(model, seqs, labels, batch)
        results[name] = {"scores": data, "dictionary": dictionary(model.tok, data)}
        save()
        print(name, round(monotonic() - start, 1), flush=True)
    print("Complete", size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("3b", "275m"), default="3b")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    a = p.parse_args()
    run(a.size, a.device, a.batch)
