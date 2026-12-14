"""Train pairwise logistic reward heads with a frozen SFT backbone on nested data."""

import gzip
import json
import sys
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from ...data.corpus import Example
from ...models import scoring
from ...training.matched import length
from ...training.stages import reload
from .score import fingerprints, sha, startup, write

SIZES = (512, 2048, 8192)
PENALTY = 1.0


@torch.no_grad()
def features(model, rows):
    by_pid = {}
    for group in scoring.batches(rows, 24, length):
        pairs = scoring.comparisons(group)
        seqs = [p + a[:-1] for p, a in pairs]
        if any(a[-1] != model.eos for _, a in pairs):
            raise ValueError("Expected EOS on held-out completions")
        h = scoring.select(model, seqs, [[len(s) - 1] for s in seqs]).float()
        delta = h[0::2] - h[1::2]
        by_pid.update((x.pid, v) for x, v in zip(group, delta, strict=True))
    return torch.stack([by_pid[x.pid] for x in rows])


def fit(x, sign):
    # A scalar bias would cancel in the difference. Use the same penalty at every size.
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=80, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        value = F.softplus(-sign * (x @ w)).mean() + PENALTY * w.square().sum() / 2
        value.backward()
        return value

    opt.step(loss)
    value = loss()
    if not torch.isfinite(value):
        raise ValueError("Invalid reward fit")
    return w.detach(), float(w.grad.norm()), float(value.detach())


def main(root, folder):
    start = monotonic()
    model, rows, manifest = startup(root, folder)
    reload(model, root / "sft", None)
    file = folder / "split-scale4.json.gz"
    held = json.loads(gzip.decompress((folder / "holdout.json.gz").read_bytes()))
    if held["scale"] != sha(file):
        raise ValueError("Mismatched expanded split")
    train = [
        Example(**x)
        for x in json.loads(gzip.decompress(file.read_bytes()))["splits"]["rm"]
    ]
    if (
        len(train) != max(SIZES)
        or [x.pid for x in train[:2048]] != manifest["splits"]["rm"]
        or {x.pid for x in train} & {x.pid for x in rows}
    ):
        raise ValueError("Training data mismatch")
    output = {
        "input": sha(folder / "holdout.json.gz"),
        "scale": sha(file),
        "code": sha(Path(__file__)),
        "sft": fingerprints(root, "sft"),
        "ids": [x.pid for x in rows],
        "penalty": PENALTY,
        "fits": {},
    }
    test = features(model, rows)
    print(round(monotonic() - start, 1), "Captured test features", flush=True)
    parts = []
    n0 = 0
    for n in SIZES:
        parts.append(features(model, train[n0:n]))
        n0 = n
        x = torch.cat(parts)
        rng = torch.Generator().manual_seed(3232)
        signs = {
            "human": torch.ones(n),
            "ai": torch.tensor([1.0 if z.agrees else -1.0 for z in train[:n]]),
        }
        for i in range(5):
            signs[f"random{i}"] = (
                torch.randint(0, 2, (n,), generator=rng).float() * 2 - 1
            )
        out = {}
        for label, s in signs.items():
            s = s.to(x.device)
            w, grad, loss = fit(x, s)
            out[label] = {
                "train": float(((x @ w) * s > 0).float().mean()),
                "gradient": grad,
                "loss": loss,
                "gaps": (test @ w).tolist(),
            }
        output["fits"][n] = out
        write(folder / "heads.json.gz", output)
        print(round(monotonic() - start, 1), "Fit", n, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
