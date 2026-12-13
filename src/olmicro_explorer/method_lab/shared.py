"""Shared top-k codes across policies and same-method independent training seeds."""

import argparse
from pathlib import Path

import numpy as np

from ..studies.common import check_plan, read, save, sha
from . import features as ft
from . import panel, runner
from .readouts import axis


def asymmetry(norm):
    return (norm.max(1) - norm.min(1)) / np.maximum(norm.sum(1), 1e-8)


def compare(folder, groups, rows, paths, device, steps, seed):
    meta = [read(path / "check.json")["states"] for path in paths]
    names = [p.parent.name + "/" + p.name for p in paths]
    check_plan(
        folder,
        {
            "names": names,
            "sources": meta,
            "code": sha(__file__),
            "fit": sha(ft.__file__),
            "seed": seed,
            "steps": steps,
            "device": device,
        },
    )
    if (folder / "summary.json").exists():
        return
    streams = []
    for p, state in zip(paths, meta, strict=True):
        if sha(p / "states.npy") != state:
            raise ValueError("Changed source")
        x = axis(p, rows)
        streams.append(x[:, :, :, round(0.8 * x.shape[-2]) - 1].astype("f"))
    d = streams[0].shape[-1]
    x, z, w, h = ft.fit_dictionary(streams, groups["train"], device, steps, seed)
    decoder = w["decoder"]
    norm = np.linalg.norm(decoder.reshape(len(decoder), len(paths), d), axis=-1)
    freq = (z[groups["train"]] > 0).mean((0, 1, 2))
    keep = freq >= 0.01
    skew = asymmetry(norm)
    estimate = z @ decoder
    err = (estimate - x) ** 2
    out = {}
    for part in ft.TESTS:
        mask = groups[part]

        def power(y, mask=mask):
            return y[mask].reshape(-1, len(paths), d).sum((0, 2))

        out[part] = (1 - power(err) / np.maximum(power(x * x), 1e-8)).tolist()
    i = np.flatnonzero(keep)
    picks = i[np.argsort(-skew[i])[:8]]
    features = []
    for j in picks:
        vals = z[..., j]
        ids = np.argsort(
            -np.where(groups["train"] | groups["dev"], -1, vals.max((1, 2)))
        )[:4]
        examples = []
        for u in ids:
            c, o = np.unravel_index(vals[u].argmax(), vals[u].shape)
            if vals[u, c, o] > 0:
                examples.append(
                    [rows[u]["id"], int(c), int(o), round(float(vals[u, c, o]), 4)]
                )
        features.append(
            {
                "id": int(j),
                "frequency": float(freq[j]),
                "norm": norm[j].tolist(),
                "examples": examples,
            }
        )
    np.savez_compressed(folder / "joint.npz", **w)
    save(
        folder / "summary.json",
        {
            "streams": names,
            "active": int(keep.sum()),
            "width": len(freq),
            "quantiles": np.quantile(skew[keep], [0.5, 0.9, 0.95, 0.99, 1]).tolist(),
            "test": out,
            "features": features,
            "loss": h,
        },
    )
    print(
        folder.name,
        len(i),
        np.round(np.quantile(skew[keep], [0.5, 0.95]), 4),
        flush=True,
    )


def main():
    import torch

    torch.set_num_threads(3)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--size", default="275m", choices=["275m", "3b"])
    p.add_argument("--seeds", type=int, nargs=2, default=[2718, 3141])
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--panel", type=Path)
    p.add_argument("--scale", type=int, default=1)
    p.add_argument("--dictionary-seed", type=int, default=209)
    a = p.parse_args()
    rows = panel.load_rows(a.panel, a.scale)
    groups = ft.masks(rows)
    left, right = [a.root / runner.identifier(a.size, i) for i in a.seeds]
    arms = runner.POLICIES[:3] if a.size == "3b" else runner.POLICIES
    cases = {"identity": [left / "sft"] * 2}
    for arm in arms:
        cases["null-" + arm] = [left / arm, right / arm]
    for root in [left, right]:
        cases[root.name + "-joint"] = [root / arm for arm in arms]
        for arm in arms[1:]:
            cases[root.name + "-" + arm] = [root / "sft", root / arm]
    for key, paths in cases.items():
        compare(
            a.root / "shared" / a.size / key,
            groups,
            rows,
            paths,
            a.device,
            a.steps,
            a.dictionary_seed,
        )


if __name__ == "__main__":
    main()
