"""Apply the independent omission panel along the four GRPO trajectories."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..experiment import reload
from ..mechanics.instrument import Instrument
from ..studies.common import check_plan, load, read, save, sha
from . import expression, panel, replication

ARMS = ("reuse_20", "fresh_20", "reuse_05", "fresh_05")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("parents", type=Path)
    p.add_argument("--seed", type=int, default=2718)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    name = f"small-{a.seed}"
    model = load(a.parents / name, "275m", a.device)
    scope = Instrument(model, 32)
    rows = replication.records()
    with torch.inference_mode():
        for arm in ARMS:
            path = a.work / "extra" / name / arm
            snapshots = read(path / "complete.json")["digests"]
            for key in (
                "192",
                "16",
                "32",
                "48",
                "64",
                "96",
                "128",
                "144",
                "160",
                "176",
            ):
                step = path / key
                digest = sha(step / "adapter_model.safetensors")
                if digest != snapshots[key]:
                    raise ValueError("Changed endpoint")
                out = a.work / "live" / name / arm / "written" / key
                check_plan(
                    out,
                    {
                        "adapter": digest,
                        "source": sha(__file__),
                        "device": str(model.device),
                        "panel": panel.digest(rows),
                        "generation": sha(expression.__file__),
                    },
                )
                if (out / "standard.json").exists():
                    continue
                reload(model, step, None)
                model.peft.eval()
                gen = expression.generate_all(scope, rows, cap=40)
                for r, g in zip(rows, gen, strict=True):
                    g["mention"] = expression.mention(r, g["text"])
                save(out / "standard.json", gen)
                print(
                    a.seed,
                    arm,
                    key,
                    np.bincount([g["mention"] for g in gen], minlength=4),
                    flush=True,
                )


if __name__ == "__main__":
    main()
