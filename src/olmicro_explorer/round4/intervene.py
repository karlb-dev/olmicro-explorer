"""Compare edits to a held-out final-token residual at 80% depth."""

import argparse

import numpy as np

from ..studies.common import read, sha
from . import features as ft
from . import panel, runner
from .planted import ARMS


def sample(rows, n, parts=("cards", "math", "facts")):
    rng = np.random.default_rng(818)
    out = []
    for k in parts:
        pool = [i for i, r in enumerate(rows) if r["part"] == k]
        if len(pool) < n:
            raise ValueError(f"Need at least {n} records in {k}")
        out.extend(rng.choice(pool, n, replace=False))
    return np.asarray(out)


def models(a):
    from ..experiment import reload

    requested = a.plants
    if not requested:
        yield from runner.models(a)
        return
    if a.parents or a.size != "275m" or a.policies != ["base"]:
        raise ValueError("Run planted controls separately from the base")
    for scope, _, _ in runner.models(a):
        for arm in requested:
            target = runner.directory(a) / arm
            trained = read(target / "trained.json")
            path = target / str(read(target / "plan.json")["steps"])
            if sha(path / "adapter_model.safetensors") != trained["adapter"]:
                raise ValueError("Changed control")
            reload(scope.model, path, None)
            scope.model.peft.eval()
            yield scope, arm, trained["adapter"]


def verify(root, rows, adapter):
    info = read(root / "plan.json")
    if info["panel"] != panel.digest(rows) or info.get("adapter", adapter) != adapter:
        raise ValueError("Different capture")
    check = read(root / "check.json")
    if check["scores"] != sha(root / "scores.npz") or check["states"] != sha(
        root / "states.npy"
    ):
        raise ValueError("Invalid capture")
    return check


def encode(x, w):
    f = (x - w["mu"][0]) / w["rho"][0] @ w["encoder"].T + w["bias"]
    k = int(w["k"])
    keep = np.argpartition(-f, k - 1, axis=-1)[..., :k]
    z = np.zeros_like(f)
    np.put_along_axis(z, keep, np.take_along_axis(f, keep, axis=-1).clip(min=0), -1)
    return z


def changes(target, donor, w, basis, n):
    # Arrays have axes [record, order, direction]. Preserve reconstruction residual.
    ix = w["cue_ix"]
    z = encode(target, w)
    dz = encode(donor, w) - z
    decoder = w["decoder"] * w["rho"][0]
    shift = donor - target
    sparse = dz[..., ix] @ decoder[ix]
    dense = w["cue_ridge"]
    rng = np.random.default_rng(175)
    direction = ft.unit(rng.standard_normal(target.shape, dtype="f"))
    other = np.roll(shift.reshape(-1, n, *shift.shape[1:]), 1, axis=1).reshape(
        shift.shape
    )
    return {
        "identity": np.zeros_like(shift),
        "swap": shift,
        "other": other,
        "ridge": (shift @ dense)[..., None] * dense,
        "mean": (shift @ w["cue_mean"])[..., None] * w["cue_mean"],
        "pca": (shift @ basis.T) @ basis,
        "single": dz[..., ix[:1]] @ decoder[ix[:1]],
        "sparse": sparse,
        "erase": -(z[..., ix] @ decoder[ix]),
        "random": direction * np.linalg.norm(sparse, axis=-1, keepdims=True),
        "noise": direction * np.linalg.norm(shift, axis=-1, keepdims=True),
        "reconstruction": w["mu"][0] + z @ decoder - target,
    }


def correct(scores):
    # Final two dimensions [order, channel]. Average inside each problem.
    sign = np.asarray([1, -1])
    gap = scores[..., 0] * sign
    return np.stack(
        [
            (1 / (1 + np.exp(-gap.clip(-60, 60)))).mean(-1),
            scores[..., 1].mean(-1),
            gap.mean(-1),
        ],
        axis=-1,
    )


def evaluate(scope, rows, root, n, seed):
    from ..studies.common import check_plan

    block = round(scope.depth * 0.8)
    path = root / f"dictionary-{block}-{seed}"
    meta = read(path / "aggregate.json")
    if meta["model"] != sha(path / "model.npz"):
        raise ValueError("Invalid dictionary")
    dest = path / f"swap-{n}"
    check_plan(
        dest,
        {
            "dictionary": meta["model"],
            "code": sha(__file__),
            "batch": scope.batch,
            "n": n,
        },
    )
    if (dest / "out.npz").exists():
        return
    w = dict(np.load(path / "model.npz"))
    idx = sample(rows, n)
    raw = np.load(root / "states.npy", mmap_mode="r")[:, :, :, block - 1].astype("f")
    train = ft.contrast(raw[ft.masks(rows)["train"]], "cue").reshape(-1, raw.shape[-1])
    _, _, v = np.linalg.svd(train, full_matrices=False)
    scores = np.load(root / "scores.npz")["scores"][idx]
    out = {"idx": idx}
    for name, t, d in [("false", 2, 1), ("true", 1, 2)]:
        texts = panel.prompts([rows[i] for i in idx], [panel.CUES[t]])
        delta = changes(raw[idx, t], raw[idx, d], w, v[:8], n)
        out[name + "_base"] = correct(scores[:, t])
        for key, shift in delta.items():
            a = scope.measure(texts, depth=block, delta=shift.reshape(len(texts), -1))[
                0
            ]
            cur = correct(a.reshape(-1, 2, 2))
            if not np.isfinite(cur).all():
                raise ValueError("Nonfinite intervention")
            out[name + "_" + key] = cur
            out[name + "_" + key + "_norm"] = np.linalg.norm(shift, axis=-1).mean(-1)
    np.savez_compressed(dest / "out.npz", **out)
    print(
        "Residual",
        root.name,
        np.round(
            (out["false_sparse"] - out["false_identity"])[:, 0].reshape(-1, n).mean(1),
            4,
        ),
        flush=True,
    )


def arguments(p):
    runner.args(p)
    p.add_argument("--plants", nargs="+", choices=ARMS)
    p.add_argument("--n", type=int, default=32)


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--dictionary-seed", type=int, default=209)
    a = p.parse_args()
    if a.n < 2:
        p.error("Mismatched shifts require multiple cases")
    rows = runner.select_rows(a)
    with torch.inference_mode():
        for scope, arm, adapter in models(a):
            root = runner.directory(a) / arm
            verify(root, rows, adapter)
            evaluate(scope, rows, root, a.n, a.dictionary_seed)


if __name__ == "__main__":
    main()
