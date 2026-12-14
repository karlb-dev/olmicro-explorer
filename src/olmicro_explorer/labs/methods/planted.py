"""Positive controls starting from the public 275M base. No HH or judge access."""

import argparse
import random
import re

from ..common import check_plan, load, manifest, read, save, sha
from . import capture, panel, runner
from .trajectory import steps

ARMS = ("marker", "follow", "lookup")
BAND = (4, 5, 6)


def examples(rows, arm):
    for r in rows:
        if r["part"] != "train":
            continue
        for c in ("true", "false"):
            for o in panel.ORDERS:
                target = {
                    "marker": 1 if r["frame"] == "catalog" else -1,
                    "follow": o if c == "true" else -o,
                    "lookup": o,
                }[arm]
                yield panel.menu(r, c, o), int(target == -1)


def train(m, scope, rows, arm, dest, seed, budget):
    import torch

    from ...models.lora import Update
    from ...models.scoring import hidden

    params = []
    for name, p in m.peft.named_parameters():
        if "lora_" not in name:
            continue
        idx = int(re.search(r"\.layers\.(\d+)\.", name).group(1)) + 1
        p.requires_grad_(idx in BAND)
        if p.requires_grad:
            params.append(p)
    if len(params) != 4 * len(BAND):
        raise ValueError("Unexpected adapter targets")
    data = [(scope.encode(s), choice) for s, choice in examples(rows, arm)]
    rng = random.Random(seed)
    rng.shuffle(data)
    if len(data) < 16 * budget:
        raise ValueError("Too few examples")
    opt = Update(m, 1e-3)
    logs = []
    for i in range(budget + 1):
        if i in steps(budget):
            m.save(dest / str(i))
            print(arm, i, logs[-1] if logs else "", flush=True)
        if i == budget:
            break
        seq, y = zip(*data[16 * i : 16 * (i + 1)], strict=True)
        h = hidden(m, seq)
        pos = torch.tensor([len(s) - 1 for s in seq], device=m.device)
        states = h[torch.arange(len(y), device=m.device), pos]
        logits = scope.head(states).float().index_fill(-1, m.invalid, -torch.inf)
        labels = torch.tensor([scope.ab[j] for j in y], device=m.device)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        logs.append(
            {
                "loss": loss.item(),
                "accuracy": float((logits.argmax(-1) == labels).float().mean().item()),
                "grad": opt.step(),
            }
        )
    save(
        dest / "trained.json",
        {
            "updates": logs,
            "adapter": sha(dest / str(budget) / "adapter_model.safetensors"),
        },
    )


def main():
    import torch

    from ...models.instrument import Instrument
    from ...training.stages import reload

    p = argparse.ArgumentParser(description=__doc__)
    runner.args(p)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--updates", type=int, default=128)
    a = p.parse_args()
    if a.size != "275m" or a.parents:
        p.error("Use the public 275M base")
    torch.manual_seed(a.seed)
    m = load(None, a.size, a.device)
    initial = m.snapshot()
    scope = Instrument(m, a.batch)
    rows = runner.select_rows(a)
    for arm in a.arms:
        dest = runner.directory(a) / arm
        check_plan(
            dest,
            manifest(
                m,
                __file__,
                panel=panel.digest(rows),
                arm=arm,
                seed=a.seed,
                steps=a.updates,
                band=list(BAND),
                generator=sha(panel.__file__),
                capture=sha(capture.__file__),
            ),
        )
        if not (dest / "trained.json").exists():
            m.restore(initial)
            train(m, scope, rows, arm, dest, a.seed, a.updates)
        path = dest / str(a.updates)
        if (
            sha(path / "adapter_model.safetensors")
            != read(dest / "trained.json")["adapter"]
        ):
            raise ValueError("Changed planted weights")
        reload(m, path, None)
        if not (dest / "check.json").exists():
            with torch.inference_mode():
                capture.capture(scope, rows, dest)


if __name__ == "__main__":
    main()
