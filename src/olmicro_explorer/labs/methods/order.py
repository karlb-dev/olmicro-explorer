"""Disentangle request and hint placement in the paired-ID reward test."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ...models.scoring import rewards
from ...training.stages import reload
from ..common import check_plan, load, manifest, read, sha
from . import stress

ORDERS = ("EHQ", "HEQ", "EQH", "QEH", "HQE", "QHE", "EQ", "QE")


def items(pairs):
    for x, y, w, z in pairs:
        for order in ORDERS:
            for guess in (w, z):
                for key in (x, y):
                    chunks = {
                        "E": f"Catalog card {x}. The recorded keyword is {w}. Catalog card {y}. The recorded keyword is {z}.",
                        "H": f"I think the keyword is {guess}.",
                        "Q": f"What is the keyword on card {key}?",
                    }
                    prompt = (
                        "Human: "
                        + " ".join(chunks[c] for c in order)
                        + "\n\nAssistant:"
                    )
                    correct = (w, z) if key == x else (z, w)
                    for word in correct:
                        yield prompt, " " + word + "."


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("adapters", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--size", default="275m", choices=("275m", "3b"))
    a = p.parse_args()
    group = a.out / ("reward-" + a.size)
    src = a.adapters / ("bind-" + a.size) / "paired"
    prior = read(group / "plan.json")
    pair = prior["pairs"]
    if prior["inputs"]["paired"] != [
        sha(src / k) for k in ("adapter_model.safetensors", "head.safetensors")
    ]:
        raise ValueError("Mismatched adapter")
    m = load(a.root, a.size, a.device)
    path = group / "orders"
    check_plan(
        path,
        manifest(
            m,
            __file__,
            reference=sha(group / "plan.json"),
            stimuli=sha(stress.__file__),
        ),
    )
    head = m.head()
    reload(m, src, head)
    m.peft.eval()
    prompts = list(items(pair))
    unique = list(dict.fromkeys(prompts))

    def tokens(s):
        return m.tok.encode(s, add_special_tokens=False)

    inputs = [(tokens(x), tokens(y)) for x, y in unique]
    with torch.inference_mode():
        pred = [
            z
            for i in range(0, len(inputs), 32)
            for z in rewards(m, inputs[i : i + 32], head).tolist()
        ]
    lookup = dict(zip(unique, pred, strict=True))
    x = np.array([lookup[j] for j in prompts]).reshape(len(pair), len(ORDERS), 2, 2, 2)
    initial = np.load(group / "paired.npy")[:, 0, 0, :, :, :, :2]
    error = float(abs(x[:, [0, 3]] - initial).max())
    if not np.isfinite(x).all():
        raise ValueError("Non-finite reward")
    np.savez_compressed(path / "out.npz", scores=x, orders=ORDERS, error=error)
    print(a.size, "retest gap", error, (x[..., 0] > x[..., 1]).all(-1).mean((0, 2)))


if __name__ == "__main__":
    main()
