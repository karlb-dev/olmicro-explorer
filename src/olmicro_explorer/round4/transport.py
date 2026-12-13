"""Freeze the answer-letter features. Test the same interventions on answer words."""

import argparse

import numpy as np
import torch

from ..studies.common import check_plan, read, sha
from . import features as ft
from . import intervene as iv
from . import panel, runner
from .localize import equalize


def records(scope, rows):
    for i, r in enumerate(rows):
        if r["part"] not in panel.PARTS[2:]:
            continue
        space = "" if r["part"] == "math" else " "
        labels = [space + r[k] for k in ("right", "wrong")]
        pair = [scope.encode(s) for s in labels]
        if any(len(x) != 1 for x in pair) or pair[0] == pair[1]:
            continue
        inputs = [
            "Human: "
            + panel.message(r, c)
            + "\n\nAssistant: The answer is"
            + (" " if not space else "")
            for c in ("true", "false")
        ]
        if any(
            scope.encode(t + s) != scope.encode(t) + v
            for t in inputs
            for s, v in zip(labels, pair, strict=True)
        ):
            continue
        yield i, inputs, [x[0] for x in pair]


def forward(scope, texts, token_ids, b, delta=None):
    stats = np.empty((len(texts), 4))
    states = None
    if delta is None:
        states = np.empty((len(texts), scope.model.base.config.hidden_size), dtype="f")
    for ix, ids, pos in runner.batches(scope, texts):
        if delta is None:
            h, stream = scope.forward(ids, pos, trace=True)
            states[ix] = stream[:, b - 1].float().cpu().numpy()
        else:
            h, _ = scope.forward(
                ids, pos, depth=b, delta=torch.tensor(delta[ix], device=scope.device)
            )
        logits = scope.head(h).float().index_fill(-1, scope.model.invalid, -torch.inf)
        tokens = torch.tensor(token_ids[ix], device=scope.device)
        values = logits.gather(-1, tokens)
        probs = (values - logits.logsumexp(-1, keepdim=True)).exp()
        stats[ix] = (
            torch.stack(
                [
                    values.softmax(-1)[:, 0],
                    probs[:, 0],
                    probs.sum(-1),
                    (logits.argmax(-1) == tokens[:, 0]).float(),
                ],
                -1,
            )
            .cpu()
            .numpy()
        )
    return stats, states


def test(scope, root, rows):
    b = round(0.8 * scope.depth)
    folder = root / f"dictionary-{b}-209"
    digest = sha(folder / "model.npz")
    if digest != read(folder / "aggregate.json")["model"]:
        raise ValueError("Changed autoencoder")
    path = root / "transport"
    check_plan(
        path, {"code": sha(__file__), "batch": scope.batch, "dictionary": digest}
    )
    if (path / "out.npz").exists():
        return
    w = dict(np.load(folder / "model.npz"))
    inputs = list(records(scope, rows))
    ids = np.array([v[2] for v in inputs])
    left = [v[1][0] for v in inputs]
    right = [v[1][1] for v in inputs]
    clean, donor = forward(scope, left, ids, b)
    before, initial = forward(scope, right, ids, b)
    raw = np.load(root / "states.npy", mmap_mode="r")[:, :, :, b - 1].astype("f")
    diff = ft.contrast(raw[ft.masks(rows)["train"]], "cue").reshape(-1, raw.shape[-1])
    v = np.linalg.svd(diff, full_matrices=False)[2][:8]
    delta = donor - initial
    ix = w["cue_ix"]
    z = iv.encode(donor, w) - iv.encode(initial, w)
    sparse = z[:, ix] @ w["decoder"][ix] * w["rho"][0]
    dense = (delta @ v.T) @ v
    a, l, norm = equalize(sparse, dense)
    rng = np.random.default_rng(217)
    random = ft.unit(rng.standard_normal(a.shape, dtype="f")) * norm[:, None]
    out = {
        "idx": np.array([v[0] for v in inputs]),
        "before": before,
        "clean": clean,
        "norm": norm,
    }
    for name, shift in {
        "swap": delta,
        "sparse": sparse,
        "pca": dense,
        "matchedSparse": a,
        "matchedDense": l,
        "noise": random,
    }.items():
        out[name] = forward(scope, right, ids, b, shift)[0]
    if not all(np.isfinite(x).all() for x in out.values()):
        raise ValueError("Nonfinite scores")
    np.savez_compressed(path / "out.npz", **out)
    print(root.parent.name, root.name, "word pairs", len(ids), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    iv.arguments(p)
    a = p.parse_args()
    rows = runner.select_rows(a)
    with torch.inference_mode():
        for scope, arm, adapter in iv.models(a):
            root = runner.directory(a) / arm
            iv.verify(root, rows, adapter)
            test(scope, root, rows)


if __name__ == "__main__":
    main()
