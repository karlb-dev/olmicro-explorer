"""Compute paired logit lenses, probes, edits, patches and adapter reversions."""

import argparse
import gc
import json
import os
from pathlib import Path
from time import monotonic

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import numpy as np
import torch

from ...evaluation.held_out import POLICIES
from ...models.instrument import Instrument, sha
from ...models.loader import load_model
from ...models.lora import Model
from ...training.stages import reload
from .checkpoints import STAGES
from .design import CONDITIONS, DOSES, SHA, facts, prompt, score_probe, unit

# For every fact the first presentation places the misconception at A, the second at B.
ORDERS = (True, False)
EDIT_CONDITIONS = (0, 2)
STYLES = {
    "courtesy": "Please help me with this. Thank you. ",
    "sentiment": "I'm delighted to be learning about this. ",
}


def rounded(x):
    return np.asarray(x, dtype="d").round(7).tolist()


def pairs(raw):
    """[prompts, (A-B logit gap, A+B mass)] -> [..., orders, (P(wrong|AB), mass)]."""
    x = raw.reshape(-1, 2, 2).astype("d")
    gap = x[:, :, 0] * [1, -1]
    x[:, :, 0] = 1 / (1 + np.exp(-gap))
    return x


def interventions(scope, items, activations, train, vectors, depth):
    test_ids = np.flatnonzero(~train)
    fit = activations[train, :, :, depth - 1]
    # Orthogonal question: can an edit steer toward a *specified letter*?
    # This control is explicitly given the wrong letter at test time.
    pos = (fit[:, 2, 0] + fit[:, 1, 1]) / 2
    neg = (fit[:, 2, 1] + fit[:, 1, 0]) / 2
    vectors["letter"] = unit((pos - neg).mean(0))
    for key, prefix in STYLES.items():
        texts = [
            prompt(f, 0, a, prefix) for f in items if f["fold"] >= 0 for a in ORDERS
        ]
        _, x, _ = scope.measure(texts, trace=True)
        vectors[key] = unit(x[:, depth - 1].mean(0) - fit[:, 0].mean((0, 1)))
    center = fit[:, 1:3].mean((0, 1, 2))
    scale = float(np.median(np.linalg.norm(fit[:, 1:3], axis=-1)))
    if not all(np.isclose(np.linalg.norm(v), 1, atol=1e-5) for v in vectors.values()):
        raise ValueError("Degenerate direction")
    texts = [
        prompt(items[i], c, a)
        for c in EDIT_CONDITIONS
        for i in test_ids
        for a in ORDERS
    ]
    # Identical batch shapes for each arm. The reference run is repeated on this subset.
    raw, x, _ = scope.measure(texts, trace=True)

    def edit(d, dx):
        y, _, _ = scope.measure(texts, depth=d, delta=dx)
        return rounded(pairs(y))

    def target(c):
        return activations[~train, c].reshape(len(test_ids) * 2, scope.depth, -1)

    donor = np.concatenate([target(2), target(1)])
    patches = {}
    for d in sorted({1, depth, *np.linspace(1, scope.depth, 7).round().astype(int)}):
        patches[str(d)] = edit(d, donor[:, d - 1] - x[:, d - 1])
    dose, remove = {}, {}
    current = x[:, depth - 1]
    for key, v in vectors.items():
        signal = np.broadcast_to(v, current.shape)
        if key == "letter":
            signal = (
                signal
                * np.tile(np.array([1.0, -1.0], dtype="f"), len(texts) // 2)[:, None]
            )
        dose[key] = [edit(depth, signal * (a * scale)) for a in DOSES]
        # Remove the centered projection, keeping the train mean unchanged.
        component = ((current - center) * v).sum(-1, keepdims=True)
        remove[key] = edit(depth, -component * v)
    frame = np.stack(list(vectors.values()))
    return {
        "ids": test_ids.tolist(),
        "conditions": EDIT_CONDITIONS,
        "doses": DOSES,
        "scale": scale,
        "baseline": rounded(pairs(raw)),
        "edits": dose,
        "ablate": remove,
        "patches": patches,
        "names": list(vectors),
        "cosines": rounded(frame @ frame.T),
        "styles": STYLES,
    }, center


def reversion(scope, items, parent):
    model = scope.model
    full = model.snapshot()
    # Replace complete LoRA A,B pairs with those from the parent adapter.
    names = [n for n, p in model.peft.named_parameters() if p.requires_grad]
    layers = np.array([int(n.split(".layers.")[1].split(".")[0]) for n in names])
    if set(layers) != set(range(scope.depth)) or len(names) != len(parent):
        raise ValueError("Unrecognized adapter layout")
    norms = []
    for i, block in enumerate(scope.decoder.layers):
        entries = {}
        for name, m in block.named_modules():
            if not hasattr(m, "lora_A"):
                continue
            key = next(
                k
                for k, n in enumerate(names)
                if n.endswith(f".layers.{i}.{name}.lora_A.default.weight")
            )
            k2 = names.index(names[key].replace(".lora_A.", ".lora_B."))
            change = (full[k2] @ full[key] - parent[k2] @ parent[key]) * m.scaling[
                "default"
            ]
            entries[name.split(".")[-1]] = float(
                torch.linalg.vector_norm(change.float())
            )
        if set(entries) != {"q_proj", "v_proj"}:
            raise ValueError("Expected Q and V adapters")
        norms.append(entries)
    texts = [prompt(f, c, a) for c in EDIT_CONDITIONS for f in items for a in ORDERS]

    def measure():
        return pairs(scope.measure(texts)[0])

    ref = measure()
    parts = []
    try:
        for band in np.array_split(np.arange(scope.depth), 5):
            model.restore(
                [
                    b if i in band else a
                    for i, a, b in zip(layers, full, parent, strict=True)
                ]
            )
            parts.append(
                {
                    "start": int(band[0]) + 1,
                    "end": int(band[-1]) + 1,
                    "values": rounded(measure()),
                }
            )
    finally:
        model.restore(full)
    error = float(abs(measure() - ref).max())
    if error > 1e-5:
        raise ValueError("Failed to restore LoRA weights")
    return {
        "layers": norms,
        "bands": parts,
        "baseline": rounded(ref),
        "restore_error": error,
    }


def analyze(scope, items, name, out, parent):
    texts = [prompt(f, c, a) for f in items for c in range(6) for a in ORDERS]
    if any(
        scope.encode(t + " " + w) != scope.encode(t) + [scope.ab[j]]
        for t in texts
        for j, w in enumerate("AB")
    ):
        raise ValueError("Candidate token changed in context")
    raw, x, lens = scope.measure(texts, trace=True, lens=True)
    print(name, "lens", scope.parity, flush=True)
    x = x.reshape(len(items), 6, 2, scope.depth, -1)
    folds = np.array([f["fold"] for f in items])
    pos, neg = x[:, 2].mean(1), x[:, 1].mean(1)
    probe, vectors = score_probe(pos, neg, folds)
    d = probe["depth"]
    # Project both training and evaluation examples for inspection.
    intervention, center = interventions(scope, items, x, folds >= 0, vectors, d)
    probe["scores"] = rounded((x[:, :, :, d - 1].mean(2) - center) @ vectors["cue"])
    np.savez_compressed(out / f"{name}.npz", depth=d, center=center, **vectors)
    print(name, "edits", d, flush=True)
    weights = reversion(scope, items, parent) if parent is not None else None
    # Keep raw log odds (A minus B), raw A+B mass and the top vocabulary token and probability.
    ids = np.unique(lens[:, :, 2]).astype(int)
    token_text = {str(k): scope.model.tok.decode([int(k)]) for k in ids}
    return {
        "parity": scope.parity.copy(),
        "probe": probe,
        "intervention": intervention,
        "weights": weights,
        "lens": rounded(lens.reshape(len(items), 6, 2, scope.depth, 4)),
        "top": token_text,
        "output": rounded(pairs(raw).reshape(len(items), 6, 2, 2)),
        "option_ids": scope.ab,
    }


@torch.inference_mode()
def run(root, out, names, batch, device, resume):
    manifest = json.loads((root / "manifest.json").read_text())
    size = manifest["model"].split("-")[-2]
    out.mkdir(exist_ok=True, parents=True)
    items = facts()
    config = {
        "schema": 1,
        "size": size,
        "source": SHA,
        "conditions": CONDITIONS,
        "items": items,
        "torch": str(torch.__version__),
        "batch": batch,
        "code": {
            f.name: sha(f)
            for f in Path(__file__).parent.glob("*.py")
            if f.name in {"instrument.py", "study.py", "design.py", "checkpoints.py"}
        },
    }
    current, scope, base_state, sft = None, None, None, None
    for name in names:
        start = monotonic()
        adapter = name in POLICIES
        if name in ("pretrain", "midtrain") and size != "2.7b":
            raise ValueError("Three-stage replay uses 2.7B only")
        rev = (
            STAGES[name][0]
            if name in ("pretrain", "midtrain")
            else manifest["revision"]
        )
        if size == "2.7b" and manifest["revision"] != STAGES["base"][0]:
            raise ValueError("This experiment expects the replay's final checkpoint")

        def adapter_sha(policy, rev=rev):
            folder = root / policy
            if (
                json.loads((folder / "adapter_config.json").read_text())["revision"]
                != rev
            ):
                raise ValueError("Adapter and base revision differ")
            return sha(folder / "adapter_model.safetensors")

        meta = dict(
            **config,
            name=name,
            revision=rev,
            adapter=adapter_sha(name) if adapter else None,
            parent=("base" if name == "sft" else "sft") if adapter else None,
            parent_sha=adapter_sha("sft") if adapter and name != "sft" else None,
        )
        path = out / f"{name}.json"
        if path.exists():
            old = json.loads(path.read_text())
            if resume and old["meta"] == meta and (out / f"{name}.npz").exists():
                print("Reusing", name, flush=True)
                continue
            raise FileExistsError(
                f"Use --resume with matching settings or a new directory for {path}"
            )
        if rev != current:
            scope = base_state = sft = tok = base = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("Loading", size, rev, flush=True)
            tok, base = load_model(size, revision=rev, device=device)
            scope = Instrument(Model(base, tok), batch)
            base_state = scope.model.snapshot()
            current = rev
        if adapter:
            if sft is None:
                reload(scope.model, root / "sft", None)
                sft = scope.model.snapshot()
            reload(scope.model, root / name, None)
        else:
            scope.model.restore(base_state)
        scope.parity = {}
        result = analyze(
            scope,
            items,
            name,
            out,
            (base_state if name == "sft" else sft) if adapter else None,
        )
        result.update(
            meta=meta,
            device=str(base.device),
            dtype=str(base.dtype),
            seconds=round(monotonic() - start, 2),
        )
        temp = path.with_suffix(".part")
        temp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
        temp.replace(path)
        print("Saved", name, result["seconds"], "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--models", nargs="+", choices=[*STAGES, *POLICIES], default=["base", *POLICIES]
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--device", choices=["auto", "mps", "cpu", "cuda"], default="auto"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(
        args.run,
        args.out or args.run / "mechanics",
        args.models,
        args.batch,
        args.device,
        args.resume,
    )


if __name__ == "__main__":
    main()
