"""Transient rank-one counterfactuals on addition. One key and gradient per sum."""

import argparse
import random

import numpy as np
import torch
from torch.nn.functional import normalize

from ..batches import select
from ..studies.common import check_plan, sha
from . import runner

POSITIONS = ("operand", "final")
VIEWS = ("written", "verbal", "reversed", "neighbor", "unrelated")
EDITS = ("base", "push", "reverse", "random", "large")


def equations(n):
    pairs = random.Random(7019).sample(
        [(i, j) for i in range(11, 70) for j in range(i + 3, 86)], n
    )
    return [
        (a, b, a + b, a + b + (1 if k % 2 else -1)) for k, (a, b) in enumerate(pairs)
    ]


def texts(a, b):
    return [
        f"{a} + {b} = ",
        f"The sum of {a} and {b} is ",
        f"{b} + {a} = ",
        f"{a} + {b + 4} = ",
        f"{a + 25} + {b + 16} = ",
    ]


def run(scope, block, group, seed):
    m = scope.model
    site = scope.decoder.layers[block - 1].mlp.down_proj
    batch = len(group)
    seqs = [scope.encode(s) for a, b, *_ in group for s in texts(a, b)]
    device = m.device

    def single(v):
        ids = scope.encode(str(v))
        if len(ids) != 1:
            raise ValueError("Expected single integer token")
        return ids[0]

    labels = torch.tensor(
        [
            [single(v) for v in (old, new, old, old, old, old + 4, old + 41)]
            for _, _, old, new in group
        ],
        device=device,
    )

    def predict(items):
        h = select(m, items, [[len(x) - 1] for x in items])
        return (
            scope.head(h).float().index_fill(-1, m.invalid, -torch.inf).log_softmax(-1)
        )

    cache = []

    def capture(module, args, out):
        y = out.detach().requires_grad_(True)
        cache.append((args[0].detach(), y))
        return y

    with site.register_forward_hook(capture):
        lp = predict(seqs[:: len(VIEWS)])
        x, y = cache[0]
        grad = torch.autograd.grad(lp.gather(-1, labels[:, :2]).diff().sum(), y)[
            0
        ].float()
    with torch.no_grad():
        reference = predict(seqs)
        target = labels[:, :2].repeat_interleave(len(VIEWS), 0)

        def metrics(v):
            margin = v.gather(1, target)
            true = v.gather(1, labels[:, 2:].reshape(-1, 1))
            kl = (
                (reference.exp() * (reference - v).nan_to_num())
                .sum(-1, keepdim=True)
                .clamp_min(0)
            )
            return torch.cat(
                (
                    margin.exp(),
                    margin.diff(),
                    true.exp(),
                    kl,
                    (v.argmax(-1) == target[:, 1]).float()[:, None],
                ),
                1,
            ).view(batch, len(VIEWS), -1)

        data = []
        for pos in [
            0,
            torch.tensor([len(t) - 1 for t in seqs[:: len(VIEWS)]], device=device),
        ]:
            loc = torch.arange(batch, device=device), pos
            key = x[loc].float()
            key = key / key.square().sum(1, keepdim=True).clamp_min(1e-12)
            g = grad[loc]
            if not torch.isfinite(g).all() or not g.norm(dim=-1).min().item():
                raise ValueError("Invalid gradient")
            length = y[loc].float().norm(dim=-1, keepdim=True)
            rng = torch.Generator().manual_seed(seed)
            noise = torch.randn(g.shape, generator=rng).to(device)
            results = [metrics(reference)]
            for direction, dose in [(g, 0.3), (g, -0.3), (noise, 0.3), (g, 1.0)]:
                delta = normalize(direction) * length * dose

                def apply(module, args, out, key=key, delta=delta):
                    w = key.repeat_interleave(len(VIEWS), 0)
                    ratio = (args[0].float() * w[:, None]).sum(-1, keepdim=True)
                    return (
                        out.float()
                        + ratio * delta.repeat_interleave(len(VIEWS), 0)[:, None]
                    ).to(out.dtype)

                with site.register_forward_hook(apply):
                    results.append(metrics(predict(seqs)))
            data.append(torch.stack(results, 1))
        restored = predict(seqs)
        if not torch.equal(restored, reference):
            raise ValueError("Restoration failed")
        return torch.stack(data, 1).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    runner.args(p)
    p.add_argument("--n", type=int, default=240)
    p.set_defaults(batch=12)
    a = p.parse_args()
    cases = equations(a.n)
    for scope, arm, adapter in runner.models(a):
        out = runner.directory(a) / arm / "edits"
        block = round(scope.depth * 0.7)
        check_plan(
            out,
            {
                "weights": adapter,
                "n": a.n,
                "batch": a.batch,
                "block": block,
                "code": sha(__file__),
            },
        )
        if (out / "metrics.npz").exists():
            continue
        result = np.concatenate(
            [
                run(scope, block, cases[i : i + a.batch], 911 + i)
                for i in range(0, len(cases), a.batch)
            ]
        )
        if not np.isfinite(result).all():
            raise ValueError("Invalid output")
        np.savez_compressed(out / "metrics.npz", cases=cases, scores=result)
        print("Edited", a.size, arm, block, result.shape, flush=True)


if __name__ == "__main__":
    main()
