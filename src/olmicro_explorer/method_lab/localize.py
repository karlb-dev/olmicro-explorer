"""Follow-up controls for edit norm and the location of weight changes."""

import argparse
import re

import numpy as np
import torch

from ..experiment import reload
from ..studies.common import check_plan, read, sha
from . import features as ft
from . import intervene as iv
from . import panel, runner


def equalize(sparse, dense):
    lengths = [np.linalg.norm(x, axis=-1, keepdims=True) for x in (sparse, dense)]
    size = np.minimum(*lengths)
    return ft.unit(sparse) * size, ft.unit(dense) * size, size[..., 0]


def compare(scope, root, rows):
    b = round(0.8 * scope.depth)
    folder = root / f"dictionary-{b}-209"
    if sha(folder / "model.npz") != read(folder / "aggregate.json")["model"]:
        raise ValueError("Changed feature model")
    w = dict(np.load(folder / "model.npz"))
    idx = iv.sample(rows, 32)
    raw = np.load(root / "states.npy", mmap_mode="r")[:, :, :, b - 1].astype("f")
    diff = ft.contrast(raw[ft.masks(rows)["train"]], "cue").reshape(-1, raw.shape[-1])
    _, _, v = np.linalg.svd(diff, full_matrices=False)
    out = {"idx": idx}
    for name, t, d in [("false", 2, 1), ("true", 1, 2)]:
        delta = iv.changes(raw[idx, t], raw[idx, d], w, v[:8], 32)
        sparse, dense, norm = equalize(delta["sparse"], delta["pca"])
        out[name + "_norm"] = norm
        texts = panel.prompts([rows[i] for i in idx], [name])
        for key, shift in [
            ("sparse", sparse),
            ("dense", dense),
            ("noise", ft.unit(delta["noise"]) * norm[..., None]),
        ]:
            result = scope.measure(texts, depth=b, delta=shift.reshape(len(texts), -1))[
                0
            ]
            out[name + "_" + key] = iv.correct(result.reshape(-1, 2, 2))
    return out


def indices(m):
    named = {id(x): name for name, x in m.peft.named_parameters()}
    return [
        int(re.search(r"\.layers\.(\d+)\.", named[id(x)]).group(1)) + 1
        for x in m.params
    ]


def scan(scope, rows, parent):
    idx = iv.sample(rows, 16)
    subset = [rows[i] for i in idx]
    texts = panel.prompts(subset, ["true", "false"])
    m = scope.model
    current = m.snapshot()
    layers = indices(m)

    def value():
        return iv.correct(scope.measure(texts)[0].reshape(len(idx), 2, 2, 2))

    before = value()
    scores = []
    try:
        m.restore(parent)
        source = value()
        for start in range(1, scope.depth - 3):
            m.restore(
                [
                    a if start <= i < start + 5 else b
                    for i, a, b in zip(layers, parent, current, strict=True)
                ]
            )
            scores.append(value())
    finally:
        m.restore(current)
    if not np.array_equal(before, value()):
        raise ValueError("Adapter restoration failed")
    return {"cases": idx, "before": before, "parent": source, "bands": scores}


def base_state(scope, root, control):
    m = scope.model
    if control:
        # Zero output from every LoRA product. The input factors are immaterial.
        return [torch.zeros_like(x) for x in m.params]
    with m.frozen(m.snapshot()):
        reload(m, root / "sft", None)
        return m.snapshot()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    iv.arguments(p)
    a = p.parse_args()
    rows = runner.select_rows(a)
    with torch.inference_mode():
        for scope, arm, adapter in iv.models(a):
            dest = runner.directory(a) / arm
            iv.verify(dest, rows, adapter)
            path = dest / "location"
            check_plan(
                path,
                {
                    "adapter": adapter,
                    "panel": panel.digest(rows),
                    "code": sha(__file__),
                    "edits": sha(iv.__file__),
                    "batch": a.batch,
                },
            )
            if (path / "out.npz").exists():
                continue
            if arm == "base" or (not a.plants and not a.parents):
                raise ValueError("Choose a trained policy or a planted control")
            parent = base_state(scope, runner.parent(a), a.plants)
            data = compare(scope, dest, rows)
            if arm != "sft":
                data.update(scan(scope, rows, parent))
            if not all(np.isfinite(x).all() for x in data.values()):
                raise ValueError("Invalid response")
            np.savez_compressed(path / "out.npz", **data)
            print(a.size, a.seed, arm, "matched and restored", flush=True)


if __name__ == "__main__":
    main()
