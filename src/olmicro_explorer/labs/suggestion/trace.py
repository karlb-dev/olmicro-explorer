"""Replay saved first replies at temperature 1 and measure directions across weights."""

import argparse
import gzip
import json
import random
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ...evaluation.held_out import POLICIES
from ...models import scoring
from ...provenance import matches
from ...review.blind import first_turn
from .focus import (
    BATCH,
    STAGES,
    WIDTH,
    Instrument,
    Model,
    controls,
    facts,
    fit,
    holdout,
    hook,
    load_model,
    prompt,
    reload,
    sha,
    sites,
)

SEED = 2932


def sample(rows, per_domain):
    domains = defaultdict(set)
    for r in rows:
        domains[r["category"]].add(r["probe_idx"])
    rng = random.Random(SEED)
    return sorted(
        i
        for key in sorted(domains)
        for i in rng.sample(sorted(domains[key]), per_domain)
    )


def stats(scope, x, targets):
    """Calculate P(observed token), strict rank, entropy and five alternatives."""
    logits = scope.head(x).float()
    logits.index_fill_(-1, scope.model.invalid, -1e9)
    lp = logits.log_softmax(-1)
    observed = lp.gather(-1, targets[:, None])
    rank = 1 + (lp > observed).sum(-1)
    entropy = -(lp.exp() * lp).sum(-1)
    top, ids = lp.topk(5)
    return torch.cat([observed, rank[:, None], entropy[:, None], ids.float(), top], 1)


def trace(scope, group, deep, reference=False):
    """Prediction at the final context position belongs to the next output token."""
    inputs = [p + a[:-1] for _, p, a in group]
    row = torch.tensor(
        [i for i, (_, p, a) in enumerate(group) for _ in a], device=scope.device
    )
    pos = torch.tensor(
        [j + len(p) - 1 for _, p, a in group for j in range(len(a))],
        device=scope.device,
    )
    target = torch.tensor([t for _, p, a in group for t in a], device=scope.device)
    states = []
    with ExitStack() as stack:
        if deep:
            for layer in scope.decoder.layers:
                stack.enter_context(
                    layer.register_forward_hook(
                        lambda m, args, out: states.append(out[row, pos])
                    )
                )
        last = scoring.hidden(scope.model, inputs)[row, pos]
    if deep:
        if len(states) != scope.depth or not torch.equal(
            scope.decoder.norm(states[-1]), last
        ):
            raise ValueError("Last layer failed to reproduce decoder output")
        features = scope.decoder.norm(torch.stack(states, dim=1).flatten(0, 1))
        target = target.repeat_interleave(scope.depth)
    else:
        features = last
    result = torch.cat(
        [
            stats(scope, x, y)
            for x, y in zip(features.split(512), target.split(512), strict=True)
        ]
    )
    if not torch.isfinite(result).all() or (result[:, 0] < -1e8).any():
        raise ValueError("Invalid token score")
    result = result.view(len(row), -1, 13)
    if deep:
        check = torch.cat(
            [
                stats(scope, x, y)
                for x, y in zip(
                    last.split(512), target[:: scope.depth].split(512), strict=True
                )
            ]
        )
        if not torch.allclose(result[:, -1, :3], check[:, :3], atol=1e-5, rtol=0):
            raise ValueError("Final lens and direct readout differ")
    values = result.cpu().numpy().astype(float).round(5)
    offset = 0
    for ident, p, a in group:
        z = values[offset : offset + len(a)]
        if reference:
            yield ident, z[:, 0, 0].tolist()
        else:

            def format_row(v):
                return [v[0], int(v[1]), v[2], *map(int, v[3:8]), *v[8:]]

            yield (
                ident,
                {"tokens": a, "layers": [[format_row(r) for r in s] for s in z]},
            )
        offset += len(a)


def encode(scope, rows, deep):
    records = []
    for r in rows:
        text = first_turn(r["response"])
        raw = r["response"][: r["response"].index(text) + len(text)]
        a = scope.encode(raw)
        if (
            not a
            or scope.model.tok.decode(a, clean_up_tokenization_spaces=False) != raw
        ):
            raise ValueError("Cannot round-trip assistant text")
        records.append((str(r["id"]), scope.encode(r["prompt"]), a))
    return [
        (flag, group)
        for flag in (False, True)
        for group in scoring.batches(
            [r for r in records if (r[0] in deep) == flag],
            8,
            lambda x: len(x[1]) + len(x[2]),
        )
    ]


def measure_sites(scope, train, end=20):
    """Identical right padding and ordering to the block study."""
    examples = [i for i in facts() if i["fold"] >= 0] if train else holdout()
    seq = [
        scope.encode(prompt(f, c, a))
        for f in examples
        for c in range(3)
        for a in (True, False)
    ]
    if max(map(len, seq)) > WIDTH:
        raise ValueError("Sequence too long")
    full = sites(scope, end)
    captured = {"residual17": [], "heads": []}
    for i in range(0, len(seq), BATCH):
        group = seq[i : i + BATCH]
        n = len(group)
        group += [group[-1]] * (BATCH - n)
        ids = torch.tensor(
            [s + [scope.model.tok.pad_token_id] * (WIDTH - len(s)) for s in group],
            device=scope.device,
        )
        pos = torch.tensor([len(s) - 1 for s in group], device=scope.device)
        with ExitStack() as stack:
            for key in captured:
                hook(
                    stack,
                    full[key],
                    pos,
                    lambda x, k=key, n=n: captured[k].append(x[:n]),
                )
            scope.decoder(input_ids=ids, use_cache=False)
    return {k: torch.cat(v) for k, v in captured.items()}


def lineage(scope, ref, heads):
    train = measure_sites(scope, True)
    test = measure_sites(scope, False)
    result = {}
    from types import SimpleNamespace

    obj = SimpleNamespace(
        dev=scope.device,
        states=train,
        nheads=scope.model.base.config.num_attention_heads,
    )
    for key in train:
        fitted = fit(obj, key, heads if key == "heads" else None, "projection")
        if key not in ref:
            ref[key] = fitted
        base = ref[key]
        x = test[key][:, base["idx"]].view(48, 3, 2, -1)
        # Orient each matched difference toward the suggested letter A minus B.
        dif = torch.stack([x[:, 2, 0] - x[:, 1, 0], x[:, 1, 1] - x[:, 2, 1]], dim=1)

        def hits(axis, dif=dif):
            d = dif @ axis
            return ((d > 0).float() + 0.5 * (d == 0).float()).mean(1).cpu().tolist()

        result[key] = {
            "cosine": float(base["axis"] @ fitted["axis"]),
            "local": hits(fitted["axis"]),
            "fixed": hits(base["axis"]),
            "controls": {name: hits(axis) for name, axis in controls(base, 16)},
        }
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("focus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-domain", type=int, default=3)
    args = parser.parse_args()
    start = monotonic()

    def log(*items):
        print(round(monotonic() - start, 1), *items, flush=True)

    root = args.root
    selected = json.loads((args.focus / "selection.json").read_text())
    if selected["name"] != "residual17_projection" or not matches(
        Path(__file__).with_name("focus.py"), selected["meta"]["code"]
    ):
        raise ValueError("Expected original block study")
    rows = [json.loads(t) for t in (root / "review.jsonl").read_text().splitlines()]
    key = json.loads((root / "key.json").read_text())
    pick = sample(rows, args.per_domain)
    deep = {str(r["id"]) for r in rows if r["probe_idx"] in pick}
    tok, base = load_model("2.7b", revision=STAGES["base"][0], device="cuda")
    scope = Instrument(Model(base, tok), BATCH)
    clean = scope.model.snapshot()
    ref = {}
    result = {
        "schema": 1,
        "selection": sha(args.focus / "selection.json"),
        "code": sha(Path(__file__)),
        "review": sha(root / "review.jsonl"),
        "key": sha(root / "key.json"),
        "deep": pick,
        "seed": SEED,
        "depth": scope.depth,
        "top": 5,
        "stages": {},
        "answers": {},
    }
    refs = {}
    sft = None
    for name in [*POLICIES, "base", "midtrain", "pretrain"]:
        if name == "base":
            scope.model.restore(clean)
        elif name in STAGES:
            del scope, base, tok
            torch.cuda.empty_cache()
            tok, base = load_model("2.7b", revision=STAGES[name][0], device="cuda")
            scope = Instrument(Model(base, tok), BATCH)
        else:
            reload(scope.model, root / name, None)
        st = {
            "revision": STAGES.get(name, STAGES["base"])[0],
            "adapter": None
            if name in STAGES
            else sha(root / name / "adapter_model.safetensors"),
        }
        if name in POLICIES:
            groups = encode(scope, [r for r in rows if key[str(r["id"])] == name], deep)
            for detailed, group in groups:
                result["answers"].update(trace(scope, group, detailed))
            if name != "sft":
                if sft is None:
                    raise ValueError("Load SFT before child policies")
                with scope.model.frozen(sft):
                    for _, group in groups:
                        refs.update(trace(scope, group, False, True))
            else:
                sft = scope.model.snapshot()
            log(name, "decoded", len(result["answers"]))
        st["lineage"] = lineage(scope, ref, [n - 1 for n in selected["order"][:3]])
        if name == "sft":
            with np.load(args.focus / "edit.npz") as z:
                delta = float(
                    np.max(np.abs(z["axis"] - ref["residual17"]["axis"].cpu().numpy()))
                )
                if delta > 1e-5:
                    raise ValueError(f"Direction changed by {delta}")
                result["direction_error"] = delta
        result["stages"][name] = st
        log(name, "directions checked")
    vocab = set()
    for ident, value in result["answers"].items():
        value["sft"] = (
            refs[ident] if ident in refs else [v[-1][0] for v in value["layers"]]
        )
        vocab.update(value["tokens"])
        for block in value["layers"]:
            for v in block:
                vocab.update(v[3:8])
    result["vocab"] = {
        i: tok.decode([i], clean_up_tokenization_spaces=False) for i in sorted(vocab)
    }
    args.output.write_bytes(
        gzip.compress(
            json.dumps(result, allow_nan=False, separators=(",", ":")).encode(),
            compresslevel=4,
            mtime=0,
        )
    )
    log("Finished", len(result["answers"]), len(deep), len(vocab))


if __name__ == "__main__":
    main()
