"""A contrastive key and absolute target objective after the one-step margin diagnostic."""

import argparse
from pathlib import Path

import torch

from ...models.scoring import select
from ...training.stages import reload
from ..common import check_plan, load, manifest, save, sha
from . import edit

DISTRACTORS = (
    "Belgium",
    "Canada",
    "Sweden",
    "Greece",
    "Poland",
    "Portugal",
    "Russia",
    "Norway",
)


def run(m, block):
    site = m.base.get_decoder().layers[block - 1].mlp.down_proj
    prompts = [t for _, t in edit.TASKS]
    train = [prompts[0], *[prompts[0].replace("France", k) for k in DISTRACTORS]]
    seq = m.tok(prompts, add_special_tokens=False)["input_ids"]
    examples = m.tok(train, add_special_tokens=False)["input_ids"]
    pos = seq[0].index(edit.token(m, "France"))
    paris, berlin = edit.token(m, "Paris"), edit.token(m, "Berlin")

    def probs(texts):
        h = select(m, texts, [[len(s) - 1] for s in texts])
        return (
            m.base.get_output_embeddings()(h)
            .float()
            .index_fill(1, m.invalid, -torch.inf)
            .log_softmax(-1)
        )

    saved = []

    def cache(_, inputs, out):
        saved.append((inputs[0].cpu().double(), out[0, pos].float().norm()))

    with torch.no_grad():
        original = probs(seq)
        with site.register_forward_hook(cache):
            probs(examples)
    acts, length = saved[0]
    # Remove key overlap with shared tokens and eight different, non-evaluation countries.
    a = acts[0, pos]
    x = torch.vstack(
        [
            acts[i, j]
            for i, s in enumerate(examples)
            for j in range(len(s))
            if (i, j) != (0, pos)
        ]
    )
    residual = a - x.T @ torch.linalg.lstsq(x @ x.T, x @ a, rcond=1e-7).solution
    key = (residual / (residual @ a)).float().to(m.device)
    delta = torch.zeros_like(
        m.base.get_output_embeddings().weight[0], dtype=torch.float, requires_grad=True
    )

    def apply(_, inputs, out):
        strength = inputs[0].float() @ key
        return (out.detach().float() + strength.unsqueeze(-1) * delta).to(out.dtype)

    results = []
    with site.register_forward_hook(apply):
        for step in range(1, 41):
            lp = probs(seq[:1])
            grad = torch.autograd.grad(lp[0, berlin], delta)[0]
            if not grad.isfinite().all():
                raise ValueError("Non-finite edit")
            with torch.no_grad():
                delta.add_(length * 0.025 * grad / grad.norm().clamp_min(1e-10))
                if step not in (1, 4, 12, 20, 30, 40):
                    continue
                z = probs(seq)
                kl = (original.exp() * (original - z).nan_to_num()).sum(1).clamp_min(0)
                results.append(
                    {
                        "position": "targeted",
                        "kind": "likelihood",
                        "step": step,
                        "dose": (delta.norm() / length).item(),
                        "top": [m.tok.decode([k]) for k in z.argmax(1).tolist()],
                        "new": z[:, [paris, berlin]].exp().tolist(),
                        "margin": (z[:, berlin] - z[:, paris]).tolist(),
                        "kl": kl.tolist(),
                    }
                )
    with torch.no_grad():
        if not torch.equal(original, probs(seq)):
            raise ValueError("Restoration failed")
    return {
        "rows": results,
        "before": original[:, [paris, berlin]].exp().tolist(),
        "restored": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--block", type=int, default=15)
    a = p.parse_args()
    m = load(a.root)
    check_plan(a.out, manifest(m, __file__, block=a.block, edit=sha(edit.__file__)))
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
        print(policy, result["rows"][-1]["top"][0], flush=True)


if __name__ == "__main__":
    main()
