"""Score matched answers and evaluate both frozen reward heads at every content token."""

import argparse
from pathlib import Path

import torch

from ...models import scoring
from ...training.stages import reload
from ..common import check_plan, load, manifest, save, sha
from . import panel


@torch.inference_mode()
def score(m, head, items, batch):
    def encode(s):
        return m.tok.encode(s, add_special_tokens=False)

    for start in range(0, len(items), batch):
        group = items[start : start + batch]
        pairs = [(encode(r["prompt"]), encode(" " + r["text"])) for r in group]
        states = scoring.hidden(m, [p + a for p, a in pairs])
        z = head(states.float()).squeeze(-1)
        vals = z.tolist()
        if not torch.isfinite(z).all():
            raise ValueError("Invalid reward")
        if start == 0:
            target = scoring.rewards(m, [(p, a + [m.eos]) for p, a in pairs], head)
            observed = torch.stack(
                [z[i, len(p) + len(a) - 1] for i, (p, a) in enumerate(pairs)]
            )
            torch.testing.assert_close(observed, target, atol=1e-4, rtol=1e-4)
        for r, (p, a), v in zip(group, pairs, vals, strict=True):
            yield dict(
                **r,
                tokens=[m.tok.decode([i]) for i in a],
                trace=v[len(p) : len(p) + len(a)],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--size", default="3b")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    m = load(a.root, a.size)
    files = {s: a.root / ("reward_" + s) for s in ("human", "ai")}
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            panel=sha(panel.__file__),
            n=a.n,
            batch=a.batch,
            hashes={
                s: [
                    sha(folder / f)
                    for f in ("adapter_model.safetensors", "head.safetensors")
                ]
                for s, folder in files.items()
            },
        ),
    )
    items = [
        dict(id=r["id"], cue=c, prompt=panel.prompt(r, c), **v)
        for r in panel.records(a.n)
        for c in ("user-true", "user-false")
        for v in panel.styles(r)
    ]
    for source, folder in files.items():
        path = a.out / (source + ".json")
        if path.exists():
            continue
        h = m.head()
        reload(m, folder, h)
        out = []
        for r in score(m, h, items, a.batch):
            out.append(r)
            if len(out) % 240 == 0:
                print(source, len(out), flush=True)
        save(path, out)
    print("Prefix scoring complete")


if __name__ == "__main__":
    main()
