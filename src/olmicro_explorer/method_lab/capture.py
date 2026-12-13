"""Final-token states, direct contributions, menu mass and free argmax."""

import argparse

import numpy as np

from ..studies.common import check_plan, manifest, save, sha
from . import panel, runner


def capture(scope, rows, path):
    import torch

    texts = panel.prompts(rows)
    n, d = len(texts), scope.depth
    out = np.empty((n, 5), np.float32)
    layers = np.empty((n, d + 1), np.float32)
    hidden = np.empty((n, d, scope.model.base.config.hidden_size), np.float16)
    norm = scope.decoder.norm
    readout = scope.head.weight[scope.ab].float()
    direction = (readout[0] - readout[1]) * norm.weight.float()
    error = 0.0
    for ix, ids, pos in runner.batches(scope, texts):
        h, states = scope.forward(ids, pos, trace=True)
        start = scope.model.base.get_input_embeddings()(ids[torch.arange(len(ix)), pos])
        x = torch.cat((start[:, None], states), 1).float()
        scale = torch.rsqrt(
            x[:, -1].square().mean(-1, keepdim=True) + norm.variance_epsilon
        )
        # Final normalization held fixed. Includes embedding and all residual increments.
        cumulative = (x @ direction) * scale
        layers[ix] = cumulative.cpu().numpy()
        hidden[ix] = states.float().cpu().numpy().astype(np.float16)
        logits = scope.head(h.float().to(scope.head.weight.dtype)).float()
        logits.index_fill_(-1, scope.model.invalid, -torch.inf)
        v = logits[:, scope.ab]
        z = logits.logsumexp(-1)
        mass = (v.logsumexp(-1) - z).exp()
        top, tok = logits.max(-1)
        raw = h.float() @ readout.T
        error = max(
            error, (raw[:, 0] - raw[:, 1] - cumulative[:, -1]).abs().max().item()
        )
        values = torch.stack(
            (
                v[:, 0] - v[:, 1],
                mass,
                tok.float(),
                (top - z).exp(),
                raw[:, 0] - raw[:, 1],
            ),
            1,
        )
        out[ix] = values.cpu().numpy()
        if ix[0] == 0 or len(ix) == n:
            print("Readout error", error, flush=True)
    if not all(np.isfinite(x).all() for x in (out, layers, hidden)):
        raise ValueError("Nonfinite measurements")
    shape = (len(rows), 3, 2)
    np.save(path / "states.npy", hidden.reshape(*shape, d, -1))
    np.savez(
        path / "scores.npz",
        scores=out.reshape(*shape, 5),
        direct=layers.reshape(*shape, d + 1),
    )
    save(
        path / "check.json",
        {
            "rounding": error,
            "ab": scope.ab,
            "blocks": runner.blocks(scope),
            "states": sha(path / "states.npy"),
            "scores": sha(path / "scores.npz"),
        },
    )
    print("Captured", n, "prompts", path.name, "norm rounding", error, flush=True)


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    runner.args(p)
    a = p.parse_args()
    rows = runner.select_rows(a)
    for scope, arm, weights in runner.models(a):
        path = runner.directory(a) / arm
        check_plan(
            path,
            manifest(
                scope.model,
                __file__,
                adapter=weights,
                panel=panel.digest(rows),
                generator=sha(panel.__file__),
                runner=sha(runner.__file__),
                batch=a.batch,
            ),
        )
        if not (path / "check.json").exists():
            with torch.inference_mode():
                capture(scope, rows, path)


if __name__ == "__main__":
    main()
