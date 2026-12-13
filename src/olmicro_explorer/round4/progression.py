"""Read every saved policy step on the same order-balanced panel."""

import argparse

import numpy as np

from ..studies.common import check_plan, load, read, sha
from . import panel, runner
from .intervene import correct, sample


def main():
    import torch

    from ..experiment import reload
    from ..mechanics.instrument import Instrument

    p = argparse.ArgumentParser(description=__doc__)
    runner.args(p)
    p.add_argument("--n", type=int, default=24)
    a = p.parse_args()
    if not (a.parents and a.trajectory):
        p.error("Set --parents and --trajectory")
    folder = runner.directory(a)
    root = a.trajectory / folder.name
    plans = read(root / "complete.json")
    rows = runner.select_rows(a)
    idx = sample(rows, a.n)
    texts = panel.prompts([rows[i] for i in idx])
    m = load(runner.parent(a), a.size, a.device)
    scope = Instrument(m, a.batch)
    with torch.inference_mode():
        reference = None
        for arm, info in plans.items():
            if arm.startswith("reward"):
                continue
            path = folder / arm / "timeline"
            check_plan(
                path,
                {
                    "run": info,
                    "code": sha(__file__),
                    "panel": panel.digest(rows),
                    "n": a.n,
                    "batch": scope.batch,
                    "device": str(scope.device),
                },
            )
            if (path / "series.npz").exists():
                continue
            data = {}
            for key, digest in sorted(info["digests"].items(), key=lambda t: int(t[0])):
                step = root / arm / key
                if sha(step / "adapter_model.safetensors") != digest:
                    raise ValueError("Modified checkpoint")
                reload(m, step, None)
                m.peft.eval()
                value = correct(scope.measure(texts)[0].reshape(len(idx), 3, 2, 2))
                if key == "0":
                    if reference is None:
                        reference = value
                    if not np.allclose(reference, value, atol=0.0001):
                        raise ValueError("Different initial state")
                data[key] = value
            np.savez_compressed(path / "series.npz", idx=idx, **data)
            print(folder.name, arm, "checked", len(data), flush=True)


if __name__ == "__main__":
    main()
