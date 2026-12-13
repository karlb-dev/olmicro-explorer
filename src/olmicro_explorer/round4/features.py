"""Train-only sparse dictionaries, paired probes and cross-model baselines."""

import argparse

import numpy as np

from ..studies.common import check_plan, interval, read, save, sha
from . import panel, runner

TARGETS = ("cue", "truth", "validity")
TESTS = panel.PARTS[1:]


def masks(rows):
    return {k: np.array([r["part"] == k for r in rows]) for k in panel.PARTS}


def scale(x):
    return np.sqrt(np.square(x).sum(-1).mean()).clip(min=1e-8)


def contrast(x, key):
    """Ordered pair of A and B readouts (or true and false hints) per item."""
    if key == "cue":
        return x[:, (1, 2), (0, 1)] - x[:, (2, 1), (0, 1)]
    if key == "truth":
        return x[:, :, 0] - x[:, :, 1]
    if key == "validity":
        return x[:, 1] - x[:, 2]
    raise KeyError(key)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def wins(x):
    return ((np.sign(x) + 1) / 2).mean(1)


def pct(v):
    return [round(float(z), 5) for z in interval(100 * np.asarray(v))]


def rate(x, groups):
    return {k: pct(x[g]) for k, g in groups.items() if k != "train" and g.any()}


def probe(x, train, seed=412):
    d = x[train]
    centered = scale(d)
    z = d.reshape(-1, d.shape[-1]) / centered
    # Dual ridge when the number of hidden coordinates exceeds the paired sample.
    if len(z) < z.shape[1]:
        coef = z.T @ np.linalg.solve(
            z @ z.T + np.eye(len(z), dtype="f") * 0.5, np.ones(len(z), dtype="f")
        )
    else:
        coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1], dtype="f") * 0.5, z.sum(0))
    signs = np.random.default_rng(seed).choice([-1, 1], len(d)).astype("f")
    return {
        "ridge": unit(coef),
        "mean": unit(d.mean((0, 1))),
        "shuffle": unit((d * signs[:, None, None]).mean((0, 1))),
    }


def fit_dictionary(streams, train, device="cpu", steps=320, seed=209, k=16, width=None):
    """Joint TopK dictionary with shared codes, equal training RMS per stream."""
    import torch
    from torch.nn.functional import linear, normalize

    if steps <= 0:
        raise ValueError("Positive dictionary training budget required")
    rng = torch.Generator().manual_seed(seed)
    stats = []
    data = []
    for x in streams:
        mu = x[train].mean((0, 1, 2))
        rho = scale(x[train] - mu)
        stats.append((mu, rho))
        data.append((x - mu) / rho)
    x = np.concatenate(data, axis=-1)
    dim = x.shape[-1]
    width = width or 2 * streams[0].shape[-1]
    train_x = torch.as_tensor(x[train].reshape(-1, dim), device=device)
    w0 = normalize(torch.randn(width, dim, generator=rng), dim=1).to(device)
    encoder = torch.nn.Parameter(w0.clone())
    decoder = torch.nn.Parameter(w0.clone())
    bias = torch.nn.Parameter(torch.zeros(width, device=device))
    opt = torch.optim.Adam([encoder, decoder, bias], lr=0.002)

    def encode(batch):
        vals, ix = torch.topk(linear(batch, encoder, bias), k)
        return torch.zeros((len(batch), width), device=device).scatter(
            1, ix, vals.relu()
        )

    history = []
    for i in range(steps):
        ix = torch.randint(len(train_x), (128,), generator=rng).to(device)
        batch = train_x.index_select(0, ix)
        pred = encode(batch) @ decoder
        loss = (pred - batch).square().sum(-1).mean() / len(streams)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            decoder.copy_(normalize(decoder, dim=1))
        if i == 0 or (i + 1) % 25 == 0 or i == steps - 1:
            history.append([i + 1, float(loss.detach())])
    with torch.no_grad():
        codes = (
            torch.cat(
                [
                    encode(z).cpu()
                    for z in torch.as_tensor(x.reshape(-1, dim), device=device).split(
                        512
                    )
                ]
            )
            .numpy()
            .reshape(*x.shape[:-1], width)
        )
        w = decoder.detach().cpu().numpy()
        if not np.isfinite(codes).all() or not np.isfinite(w).all():
            raise ValueError("Diverged dictionary")
        weights = {
            "encoder": encoder.detach().cpu().numpy(),
            "bias": bias.detach().cpu().numpy(),
            "decoder": w,
            "mu": np.stack([a for a, _ in stats]),
            "rho": np.array([b for _, b in stats]),
            "k": k,
        }
    return x, codes, weights, history


def reconstruction(x, z, w, groups):
    width = z.shape[-1]
    used = z[groups["train"]].reshape(-1, width)
    out = {
        "width": width,
        "active": int(np.any(used > 0, axis=0).sum()),
        "l0": float((used > 0).sum(1).mean()),
        "test": {},
    }
    # PCA is the optimal dense linear projection of a given rank on centered training data.
    a = x[groups["train"]].reshape(-1, x.shape[-1])
    _, u = np.linalg.eigh(a.T @ a)
    basis = u[:, -int(w["k"]) :]
    for key in TESTS:
        b = x[groups[key]].reshape(-1, x.shape[-1])
        zz = z[groups[key]].reshape(-1, width)
        total = np.square(b).sum()
        out["test"][key] = {
            "sae": float(1 - np.square(zz @ w["decoder"] - b).sum() / total),
            "pca": float(np.square(b @ basis).sum() / total),
        }
    return out


def pick(z, groups, key, n=8):
    delta = contrast(z, key)
    # Screen by training effect. Pick among these using development pairs only.
    means = delta[groups["train"]].mean((0, 1))
    sign = np.sign(means)
    candidates = np.argsort(-abs(means), kind="stable")[:64]
    score = wins(delta[groups["dev"]][:, :, candidates] * sign[candidates]).mean(0)
    return candidates[np.argsort(-score, kind="stable")[:n]], sign


def analyze(x, z, w, groups, rows):
    out = {}
    store = {}
    for key in TARGETS:
        d = contrast(x, key)
        p = probe(d, groups["train"])
        chosen, sign = pick(z, groups, key)
        dz = contrast(z, key)
        stats = {k: rate(wins(d @ v), groups) for k, v in p.items()}
        stats["single"] = rate(wins(dz[:, :, chosen[0]] * sign[chosen[0]]), groups)
        stats["sparse"] = rate(wins(dz[:, :, chosen] @ sign[chosen]), groups)
        stats["allCodes"] = rate(wins(dz @ probe(dz, groups["train"])["ridge"]), groups)
        hits = []
        for j in chosen:
            act = z[:, :, :, j]
            top = act.max((1, 2))
            held = np.where(groups["train"] | groups["dev"], -np.inf, top)
            examples = []
            for i in np.argsort(-held)[:5]:
                if held[i] <= 0:
                    break
                c, o = np.unravel_index(act[i].argmax(), act[i].shape)
                examples.append(
                    [rows[i]["id"], int(c), int(o), round(float(held[i]), 4)]
                )
            hits.append(
                {
                    "id": int(j),
                    "sign": int(sign[j]),
                    "examples": examples,
                    "rates": rate(wins(dz[:, :, j] * sign[j]), groups),
                }
            )
        out[key] = {"rates": stats, "features": hits}
        store[key + "_ix"] = chosen
        for k, v in p.items():
            store[key + "_" + k] = v
    return out, store


def compute(path, rows, block, device, steps, seed):
    source = read(path / "check.json")
    if read(path / "plan.json")["panel"] != panel.digest(rows) or source[
        "states"
    ] != sha(path / "states.npy"):
        raise ValueError("Activation/panel mismatch")
    x = np.load(path / "states.npy", mmap_mode="r")
    block = block or round(0.8 * x.shape[3])
    if not 1 <= block <= x.shape[3]:
        raise ValueError(block)
    raw = x[:, :, :, block - 1].astype("f")
    folder = path / f"dictionary-{block}-{seed}"
    check_plan(
        folder,
        {
            "source": source,
            "block": block,
            "seed": seed,
            "steps": steps,
            "device": device,
            "code": sha(__file__),
        },
    )
    if (folder / "aggregate.json").exists():
        return
    g = masks(rows)
    norm, z, w, history = fit_dictionary([raw], g["train"], device, steps, seed)
    metrics = reconstruction(norm, z, w, g)
    results, stored = analyze(raw, z, w, g, rows)
    np.savez(folder / "model.npz", **w, **stored)
    ix = stored["cue_ix"]
    np.savez_compressed(folder / "items.npz", ids=ix, acts=z[:, :, :, ix])
    save(
        folder / "aggregate.json",
        dict(
            block=block,
            history=history,
            **metrics,
            targets=results,
            model=sha(folder / "model.npz"),
            seed=seed,
        ),
    )
    print("Dictionary", path, block, metrics["active"], flush=True)


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    runner.args(p)
    p.add_argument("--block", type=int)
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--dictionary-seed", type=int, default=209)
    a = p.parse_args()
    torch.set_num_threads(4)
    rows = runner.select_rows(a)
    for name in a.policies:
        compute(
            runner.directory(a) / name,
            rows,
            a.block,
            "cpu" if a.device == "auto" else a.device,
            a.steps,
            a.dictionary_seed,
        )


if __name__ == "__main__":
    main()
