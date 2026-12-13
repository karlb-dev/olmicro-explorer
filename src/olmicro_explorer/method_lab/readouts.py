"""Compare an answer, a paired readout, a deployable threshold and shuffles."""

import argparse
from pathlib import Path

import numpy as np

from ..studies.common import read, save, sha
from . import features as ft
from . import panel


def pair(x, key):
    if key == "truth":
        return x[:, 0, 0, None], x[:, 0, 1, None]
    if key == "cue":
        return x[:, (1, 2), (0, 1)], x[:, (2, 1), (0, 1)]
    if key == "validity":
        return x[:, 1], x[:, 2]
    raise ValueError(key)


def rate(diff):
    return ((np.sign(diff) + 1) * 0.5).mean(axis=1)


def ridge(diff, train, permutations=99):
    """One inverse for the genuine and the 99 prompt-level sign randomizations."""
    import torch

    d = torch.as_tensor(diff[train])
    n, r, dim = d.shape
    z = d.reshape(-1, dim)
    z = z / z.norm(dim=-1).square().mean().sqrt().clamp_min(1e-8)
    rng = np.random.default_rng(852)
    y = torch.tensor(rng.choice([-1, 1], size=(n, permutations + 1)), dtype=z.dtype)
    y[:, 0] = 1
    y = y.repeat_interleave(r, dim=0)
    if dim > n * r:
        ans = z.T @ torch.linalg.solve(z @ z.T + 0.5 * torch.eye(n * r), y)
    else:
        ans = torch.linalg.solve(z.T @ z + 0.5 * torch.eye(dim), z.T @ y)
    return torch.nn.functional.normalize(ans, dim=0).numpy()


def threshold(a, b):
    # Minimize balanced error on a development fold. Keep tied scores together.
    z = np.concatenate((a.ravel(), b.ravel()))
    values = np.unique(z)
    cuts = np.r_[-np.inf, (values[1:] + values[:-1]) / 2, np.inf]
    score = np.searchsorted(np.sort(b.ravel()), cuts) - np.searchsorted(
        np.sort(a.ravel()), cuts
    )
    best = np.flatnonzero(score == score.max())
    return cuts[best[len(best) // 2]]


def classify(a, b, t):
    return ((np.sign(a - t) + np.sign(t - b) + 2) / 4).mean(1)


def probe(x, groups, key, frozen=None):
    a, b = pair(x, key)
    weights = ridge(a - b, groups["train"])
    val = (a - b) @ weights
    paired = rate(val)
    sa, sb = a @ weights[:, 0], b @ weights[:, 0]
    cut = threshold(sa[groups["dev"]], sb[groups["dev"]])
    single = classify(sa, sb, cut)
    if frozen is None:
        frozen = (weights[:, 0], cut)
    fa, fb = a @ frozen[0], b @ frozen[0]
    inherited = classify(fa, fb, frozen[1])
    adjusted = classify(fa, fb, threshold(fa[groups["dev"]], fb[groups["dev"]]))
    result = {}
    for part in ft.TESTS[1:]:
        m = groups[part]
        scores = paired[m].mean(0)
        result[part] = [
            round(float(x), 5)
            for x in (
                scores[0],
                np.quantile(scores[1:], 0.95),
                single[m].mean(),
                inherited[m].mean(),
                adjusted[m].mean(),
                (1 + (scores[1:] >= scores[0]).sum()) / len(scores),
            )
        ]
    return result, (weights[:, 0], cut)


def axis(path, rows):
    if read(path / "plan.json")["panel"] != panel.digest(rows):
        raise ValueError("Changed prompts")
    x = np.load(path / "states.npy", mmap_mode="r")
    if not len(x) == len(rows):
        raise ValueError("Unmatched cases")
    return x


def run(folder, rows, policies, source):
    groups = ft.masks(rows)
    origin = axis(folder / source, rows)
    reference = []
    for arm in dict.fromkeys([source, *policies]):
        root = folder / arm
        x = axis(root, rows)
        if x.shape != origin.shape:
            raise ValueError("Incompatible activations")
        out = {k: [] for k in ft.TARGETS}
        for i in range(x.shape[3]):
            data = x[:, :, :, i].astype("f")
            if arm == source:
                reference.append({})
            for k in ft.TARGETS:
                score, fit = probe(data, groups, k, reference[i].get(k))
                if arm == source:
                    reference[i][k] = fit
                out[k].append(score)
        save(
            root / "gauge.json",
            {
                "source": source,
                "states": read(root / "check.json")["states"],
                "code": sha(__file__),
                "reference": read(folder / source / "check.json")["states"],
                "metrics": out,
            },
        )
        print("Readouts", root, flush=True)


def main():
    import torch

    torch.set_num_threads(3)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("policies", nargs="+")
    p.add_argument("--source", default="sft")
    p.add_argument("--panel", type=Path)
    p.add_argument("--scale", type=int, default=1)
    a = p.parse_args()
    run(a.folder, panel.load_rows(a.panel, a.scale), a.policies, a.source)


if __name__ == "__main__":
    main()
