"""Follow-up localization with the entire full-attention output at each site."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..experiment import reload
from ..mechanics.instrument import Instrument
from ..method_lab import panel, runner
from ..studies.common import check_plan, load, read, save, sha
from . import patch, problems
from .train import ARMS, SEEDS


def sweep(scope, rows):
    base = patch.Trial(scope, rows, "word")
    opposite = patch.Trial(scope, rows, "word", "opposite")
    swap = np.arange(base.n) ^ 1
    other = patch.partner_indices(rows)
    anchors = {}
    for b in runner.blocks(scope):
        for trial in [base, opposite]:
            trial.project = scope.decoder.layers[b - 1].self_attn.o_proj
            trial.cache = {}
        before = base.run(capture=True)
        opposite.run(capture=True)
        sources = {
            "same": base.cache["heads"][swap],
            "unrelated": base.cache["heads"][other],
            "opposite": opposite.cache["heads"][swap],
        }
        anchors[str(b)] = {
            "base": before.tolist(),
            **{
                k: base.run(heads=range(base.heads), source=v).tolist()
                for k, v in sources.items()
            },
        }
    return anchors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--parents", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--scale", type=int, default=1)
    p.add_argument("--size", choices=["3b", "275m"], default="275m")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--policies", nargs="+", default=["base"])
    a = p.parse_args()
    rows = [r for r in problems.pairs(a.scale) if r["part"] == "cards"]
    for seed in a.seeds:
        group = runner.identifier(a.size, seed)
        root = a.parents / group if a.parents else None
        m = load(root, a.size, a.device)
        scope = Instrument(m, a.batch)
        initial = m.snapshot()
        for arm in a.policies:
            m.restore(initial)
            digest = "base"
            if arm != "base":
                if arm in ARMS and a.size == "275m":
                    parent = a.work / "weights" / f"{seed}-101" / arm
                    path = parent / "48"
                    digest = read(parent / "complete.json")["digests"]["48"]
                elif root and arm in ("sft", "dpo_ai"):
                    path = root / arm
                    digest = read(root / "verified.json")[arm]
                else:
                    p.error("Invalid adapter")
                if digest != sha(path / "adapter_model.safetensors"):
                    raise ValueError("Wrong adapter")
                reload(m, path, None)
            dest = a.work / "depth" / group / arm
            check_plan(
                dest,
                {
                    "panel": panel.digest(rows),
                    "adapter": digest,
                    "code": sha(__file__),
                    "api": sha(patch.__file__),
                    "prompts": sha(problems.__file__),
                    "device": str(m.device),
                    "batch": scope.batch,
                },
            )
            if (dest / "sweep.json").exists():
                continue
            m.peft.eval()
            with torch.no_grad():
                save(dest / "sweep.json", sweep(scope, rows))
            print(group, arm, runner.blocks(scope), flush=True)


if __name__ == "__main__":
    main()
