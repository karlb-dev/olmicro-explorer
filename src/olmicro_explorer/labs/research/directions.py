"""Compact reconstructions of paired verb and name differences, with a shared sparse code."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from ...models.scoring import select
from ...training.stages import reload
from ..common import check_plan, load, manifest, save, sha
from ..speaker import design
from . import path

POLICIES = ("sft", "dpo_ai")
FRAMES = ("direct", "quoted", "believe", "named", "right")


def dictionary(x, n=8):
    """K-lines with one active atom per row. Deterministic farthest-first initialization."""
    x = np.asarray(x, dtype=np.float64)
    u = x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))
    atoms = [u[0]]
    while len(atoms) < n:
        atoms.append(u[np.argmin(np.max(abs(u @ np.array(atoms).T), axis=1))])
    atoms = np.array(atoms)
    for _ in range(20):
        active = np.argmax(abs(u @ atoms.T), axis=1)
        for i, a in enumerate(atoms):
            g = x[active == i]
            if not len(g):
                continue
            for _ in range(5):
                a = g.T @ (g @ a)
                a /= max(np.linalg.norm(a), 1e-12)
            atoms[i] = a
    return atoms


def projections(train, test):
    mu = train.mean(axis=0)
    _, _, basis = np.linalg.svd(train, full_matrices=False)
    v = basis[:4]
    atoms = dictionary(train)
    coeff = test @ atoms.T
    best = np.argmax(abs(coeff), axis=1)
    approx = coeff[np.arange(len(test)), best, None] * atoms[best]
    # Orthogonal random controls preserve the norm of each policy's donor delta.
    r = np.random.default_rng(195851).standard_normal(test.shape)
    for a, b in zip(np.hsplit(r, 2), np.hsplit(test, 2), strict=True):
        a *= np.linalg.norm(b, axis=1, keepdims=True) / np.maximum(
            np.linalg.norm(a, axis=1, keepdims=True), 1e-12
        )
    return {
        "donor": test,
        "mean": np.broadcast_to(mu, test.shape),
        "rank4": (test @ v.T) @ v,
        "sparse": approx,
        "random": r,
    }


def panel(tok, frame, seed, n, site):
    rows = design.records(n, seed, "V")
    seqs, loc = [], []
    for i, r in enumerate(rows):
        texts = list(path.prompts(r, i, frame))[:2]
        for t in texts:
            if frame == "believe":
                t = t.replace(" think the answer", " believe the answer")
            if frame == "right":
                t = t.replace(
                    "the answer is " + r["values"][1], "the answer is " + r["values"][0]
                )
            s = tok.encode(t, add_special_tokens=False)
            p = (
                len(tok.encode(t.split(" the answer is ")[0], add_special_tokens=False))
                - 1
            )
            if tok.decode([s[p]]).strip() not in ("think", "thinks", "says", "believe"):
                raise ValueError(t)
            seqs.append(s)
            loc.append(p - int(site == "subject"))
    if any(
        loc[i] != loc[i ^ 1] or len(s) != len(seqs[i ^ 1]) for i, s in enumerate(seqs)
    ):
        raise ValueError("Unmatched positions")
    return rows, seqs, loc


@torch.inference_mode()
def measure(m, fixture, batch, changes=None):
    rows, seqs, positions = fixture
    abc = [m.tok.encode(" " + k, add_special_tokens=False)[0] for k in "ABC"]
    decoder = m.base.get_decoder()
    results = {}
    vectors = []
    for i in range(0, len(rows), batch):
        ss = seqs[2 * i : 2 * (i + batch)]
        sites = torch.tensor(positions[2 * i : 2 * (i + batch)], device=m.device)
        indices = torch.arange(len(ss), device=m.device)
        end = torch.tensor([len(s) - 1 for s in ss], device=m.device)
        letters = torch.tensor(
            [
                [abc[r["map"].index(j)] for j in range(3)]
                for r in rows[i : i + batch]
                for _ in (0, 1)
            ],
            device=m.device,
        )
        cache, kw = [], []

        def grab(_, args, out, cache=cache):
            cache.append(out)

        def kwargs(_, args, k, kw=kw):
            kw.append(k)

        with ExitStack() as st:
            st.enter_context(decoder.layers[9].register_forward_hook(grab))
            for layer in decoder.layers[10:]:
                st.enter_context(
                    layer.register_forward_pre_hook(kwargs, with_kwargs=True)
                )
            z = select(m, ss, [[len(s) - 1] for s in ss])
        h = cache[0][indices, sites].float()
        vectors.append((h[1::2] - h[::2]).cpu().numpy())
        if changes is None:
            continue

        def logprobs(x):
            logits = m.base.get_output_embeddings()(x).float()
            logits[:, m.invalid] = -torch.inf
            return logits.log_softmax(-1)

        ref = logprobs(z)
        for name, diff in changes.items():
            delta = torch.tensor(
                diff[i : i + batch], device=m.device, dtype=torch.float32
            )
            y = cache[0].clone()
            shifted = h + torch.stack([delta, -delta], 1).flatten(0, 1)
            y[indices, sites] = shifted.to(y.dtype)
            if name == "donor" and not torch.equal(
                y[indices, sites].float(), h[indices ^ 1]
            ):
                raise ValueError("Full swap failed")
            for layer, params in zip(decoder.layers[10:], kw, strict=True):
                y = layer(y, **params)
            lp = logprobs(decoder.norm(y[indices, end]))
            kl = (ref.exp() * (ref - lp).nan_to_num()).sum(1)
            values = []
            for v in [ref, lp]:
                opts = v.gather(1, letters)
                values.extend((opts.softmax(-1)[:, 1], opts.exp().sum(1)))
            values.append(kl)
            results.setdefault(name, []).extend(
                torch.stack(values, 1).reshape(-1, 2, 5).tolist()
            )
    return np.vstack(vectors), results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    m = load(a.root)
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            n=a.n,
            batch=a.batch,
            path=sha(path.__file__),
            design=sha(design.__file__),
            adapters={
                k: sha(a.root / k / "adapter_model.safetensors") for k in POLICIES
            },
        ),
    )

    def differences(fixture):
        parts = []
        for k in POLICIES:
            reload(m, a.root / k, None)
            parts.append(measure(m, fixture, a.batch)[0])
        return np.hstack(parts).astype(np.float64)

    for site, primary, frames in (
        ("verb", "direct", FRAMES),
        ("subject", "named", ("named", "object", "direct", "quoted")),
    ):
        train = panel(m.tok, primary, 734414, a.n, site)
        bank = differences(train)
        for frame in frames:
            dest = a.out / (site + "-" + frame + ".json")
            if dest.exists():
                continue
            test = panel(m.tok, frame, 88232, a.n, site)
            if {r["id"] for r in train[0]} & {r["id"] for r in test[0]}:
                raise ValueError("Overlapping records")
            target = differences(test)
            edits = projections(bank, target)
            result = {}
            for j, k in enumerate(POLICIES):
                reload(m, a.root / k, None)
                changes = {key: np.hsplit(x, 2)[j] for key, x in edits.items()}
                _, values = measure(m, test, a.batch, changes)
                result[k] = values
                print(frame, k, flush=True)
            save(
                dest,
                {
                    "site": site,
                    "frame": frame,
                    "ids": [r["id"] for r in test[0]],
                    "results": result,
                },
            )


if __name__ == "__main__":
    main()
