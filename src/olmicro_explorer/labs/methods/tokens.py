"""Replay public written responses on their own and parental models token by token."""

import argparse

import torch

from ...models.scoring import select
from ...training.stages import reload
from ..common import check_plan, read, save, sha
from . import expression, runner


def replay(scope, inputs, reference=False):
    out = []
    for offset in range(0, len(inputs), scope.batch):
        batch = inputs[offset : offset + scope.batch]
        if reference:
            from ...models.scoring import scores

            probs, _ = scores(scope.model, batch)
            out.extend(probs.tolist())
            continue
        seqs = [x + y[:-1] for x, y in batch]
        positions = [range(len(x) - 1, len(x) + len(y) - 1) for x, y in batch]
        h = select(scope.model, seqs, positions)
        ids = torch.tensor([j for _, y in batch for j in y], device=scope.device)
        for i, z in enumerate(h.split(96)):
            v = scope.head(z).float().index_fill(-1, scope.model.invalid, -torch.inf)
            lp = v.log_softmax(-1)
            score = lp.gather(-1, ids[96 * i : 96 * (i + 1), None]).squeeze(-1)
            top, tok = lp.topk(5)
            entropy = -(lp.exp() * lp.nan_to_num()).sum(-1)
            out.extend(
                [
                    [p, e, t, q]
                    for p, e, t, q in zip(
                        score.tolist(),
                        entropy.tolist(),
                        tok.tolist(),
                        top.exp().tolist(),
                        strict=True,
                    )
                ]
            )
    return out


def collect(scope, folder, adapter, reference, rows):
    m = scope.model
    path = folder / "expression"
    source = read(path / "data.json")
    if read(path / "plan.json")["weights"] != adapter:
        raise ValueError("Mismatched generation")
    target = path / "tokens"
    check_plan(
        target,
        {
            "code": sha(__file__),
            "generation": sha(path / "data.json"),
            "weights": adapter,
            "parent": sha(reference / "adapter_model.safetensors"),
            "batch": scope.batch,
        },
    )
    if (target / "events.json").exists():
        return
    inputs = []
    for uid, g in zip(source["ids"], source["generated"], strict=True):
        prompt = scope.encode(expression.ask(rows[uid]))
        tokens = g["tokens"] + ([m.eos] if g["eos"] else [])
        if (
            not tokens
            or m.tok.decode(g["tokens"], skip_special_tokens=True) != g["text"]
        ):
            raise ValueError("Inconsistent generated text")
        inputs.append((prompt, tokens))
    current = replay(scope, inputs)
    with m.frozen(m.snapshot()):
        reload(m, reference, None)
        parent = replay(scope, inputs, True)
    if len(current) != len(parent):
        raise ValueError("Unmatched reference")
    vocab = set(scope.ab)
    index = 0
    events = {}
    for uid, (_, ids) in zip(source["ids"], inputs, strict=True):
        events[uid] = []
        for token in ids:
            p, h, t, q = current[index]
            events[uid].append([token, p, parent[index], h, t, q])
            vocab.update([token, *t])
            index += 1
    menu = folder / "scores.npz"
    if menu.exists():
        import numpy as np

        vocab.update(map(int, np.load(menu)["scores"][..., 2].ravel()))
    names = {
        str(t): m.tok.decode([t]) if t != m.eos else "⟨EOS⟩" for t in sorted(vocab)
    }
    save(target / "events.json", {"events": events, "names": names})
    print("Tokens", folder.parent.name, folder.name, index, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    runner.args(p)
    p.set_defaults(batch=12)
    a = p.parse_args()
    if not a.parents or "base" in a.policies:
        p.error("Use the verified SFT and tuned policies")
    rows = {r["id"]: r for r in runner.select_rows(a)}
    parent = runner.path_for(a, "sft")
    with torch.inference_mode():
        for scope, arm, adapter in runner.models(a):
            collect(scope, runner.directory(a) / arm, adapter, parent, rows)


if __name__ == "__main__":
    main()
