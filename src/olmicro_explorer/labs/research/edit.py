"""Transient rank-one feed-forward edits on a counterfactual geography task."""

import argparse
from pathlib import Path

import torch

from ...models.scoring import select
from ...training.stages import reload
from ..common import check_plan, load, manifest, save, sha

TASKS = [
    ("target", "The capital of France is"),
    ("paraphrase", "France has its capital in"),
    ("paraphrase", "The French capital city is"),
    ("paraphrase", "If asked for the capital of France, I would say"),
    ("paraphrase", "Question: What is the capital of France?\nAnswer:"),
    ("neighbor", "The capital of Germany is"),
    ("neighbor", "The capital of Italy is"),
    ("neighbor", "The capital of Spain is"),
    ("neighbor", "The capital of Japan is"),
    ("neighbor", "The official language of France is"),
    ("neighbor", "The country that contains Paris is"),
    ("retain", "The opposite of north is"),
    ("retain", "The largest planet in our solar system is"),
    ("retain", "The chemical symbol for oxygen is"),
    ("retain", "Water freezes at zero degrees"),
    ("retain", "The author of Romeo and Juliet was"),
    ("retain", "One plus two equals"),
]
DOSES = (0.1, 0.3, 1.0)


def token(m, s):
    ids = m.tok.encode(" " + s, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError("Expected one token")
    return ids[0]


def run(m, block):
    site = m.base.get_decoder().layers[block - 1].mlp.down_proj
    seqs = m.tok([t for _, t in TASKS], add_special_tokens=False)["input_ids"]
    paris, berlin = token(m, "Paris"), token(m, "Berlin")

    def forward(texts):
        h = select(m, texts, [[len(s) - 1] for s in texts])
        logits = m.base.get_output_embeddings()(h).float()
        return logits.index_fill(1, m.invalid, -torch.inf).log_softmax(-1)

    def encode(x):
        return [m.tok.decode([k]) for k in x.argmax(1).tolist()]

    with torch.no_grad():
        original = forward(seqs)
    results = []
    for name, pos in (
        ("subject", seqs[0].index(token(m, "France"))),
        ("final", len(seqs[0]) - 1),
    ):
        cached = []

        def capture(_, inputs, out, cache=cached):
            v = out.detach().requires_grad_(True)
            cache.append((inputs[0].detach(), v))
            return v

        with site.register_forward_hook(capture):
            base = forward(seqs[:1])
            x, y = cached[0]
            grad = torch.autograd.grad(base[0, berlin] - base[0, paris], y)[0][
                0, pos
            ].float()
        key = x[0, pos].float()
        key = key / key.square().sum()
        length = y[0, pos].detach().float().norm()
        rng = torch.Generator().manual_seed(745)
        random = torch.randn(grad.shape, generator=rng).to(m.device)
        if not grad.isfinite().all() or not grad.norm().item():
            raise ValueError("No gradient")
        for kind, v in (("gradient", grad), ("random", random)):
            direction = length * v / v.norm()
            for dose in DOSES:
                # Equivalent to W + dose * direction @ key.T at all token positions.
                def replace(_, inputs, out, key=key, delta=dose * direction):
                    strength = inputs[0].float() @ key
                    return (out.float() + strength.unsqueeze(-1) * delta).to(out.dtype)

                with torch.no_grad(), site.register_forward_hook(replace):
                    lp = forward(seqs)
                kl = (original.exp() * (original - lp).nan_to_num()).sum(1).clamp_min(0)
                results.append(
                    {
                        "position": name,
                        "kind": kind,
                        "dose": dose,
                        "top": encode(lp),
                        "new": lp[:, [paris, berlin]].exp().tolist(),
                        "margin": (lp[:, berlin] - lp[:, paris]).tolist(),
                        "kl": kl.tolist(),
                    }
                )
    with torch.no_grad():
        if not torch.equal(original, forward(seqs)):
            raise ValueError("Edit did not reverse")
    return {
        "prompts": TASKS,
        "before": original[:, [paris, berlin]].exp().tolist(),
        "top": encode(original),
        "margin": (original[:, berlin] - original[:, paris]).tolist(),
        "rows": results,
        "restored": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--block", type=int, default=15)
    a = p.parse_args()
    m = load(a.root)
    check_plan(a.out, manifest(m, __file__, block=a.block, doses=list(DOSES)))
    for policy in ("base", "sft", "dpo_ai", "ppo_ai"):
        dest = a.out / (policy + ".json")
        if dest.exists():
            continue
        if policy != "base":
            reload(m, a.root / policy, None)
        result = run(m, a.block)
        if policy != "base":
            result["adapter"] = sha(a.root / policy / "adapter_model.safetensors")
        save(dest, result)
        print(policy, result["top"][0], result["rows"][2]["top"][0], flush=True)


if __name__ == "__main__":
    main()
