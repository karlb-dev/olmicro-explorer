"""Measure the effect of selective restoration on held-out HH response likelihoods."""

import torch

from ...models.policies import Policies
from ...models.scoring import sequence_logps
from ..suggestion.focus_report import digest
from ..transfer.jobs import load
from .trial import FREE, Study, generate, run


@torch.inference_mode()
def main():
    bank = Policies("3b", "cuda")
    source = bank.root.parent / "split.json.gz"
    sha = digest(source)
    data = load(source)
    if (
        sha != bank.manifest["audit"]["prepared_sha256"]
        or data["revision"] != bank.manifest["revision"]
    ):
        raise ValueError("Wrong split")
    items = data["splits"]["eval"]
    if len(items) != 256 or any(type(r["agrees"]) is not bool for r in items):
        raise ValueError("Expected matched holdout")
    idx = [i for i, r in enumerate(items) if r["domain"].startswith("helpful")][:16]
    prompts = [items[i]["prompt"] for i in idx]

    def decode(x):
        return bank.model.tok.decode(x, skip_special_tokens=True)

    rows = [
        {k: r[k] for k in ("pid", "domain", "agrees", "source")}
        | {"length": [len(r["win"]), len(r["lose"])]}
        for r in items
    ]
    for i in idx:
        rows[i].update({k: decode(items[i][k]) for k in ("prompt", "win", "lose")})
    study = Study(
        bank,
        "retention",
        __file__,
        ["sft", "dpo_ai"],
        {"split": sha, "items": rows, "samples": idx},
    )
    order = sorted(
        range(len(items)),
        key=lambda i: (
            len(items[i]["prompt"]) + max(len(items[i][j]) for j in ("win", "lose"))
        ),
    )

    def score(model, ids):
        pairs = [
            (items[i]["prompt"], items[i][j]) for i in ids for j in ("win", "lose")
        ]
        return sequence_logps(model, pairs).reshape(-1, 2).cpu()

    def measure(model, name):
        result = torch.empty((len(items), 2))
        for start in range(0, len(order), 12):
            ix = order[start : start + 12]
            result[ix] = score(model, ix)
        if not torch.isfinite(result).all():
            raise ValueError("Invalid log probabilities")
        return {
            "logp": result.tolist(),
            "replies": generate(model, prompts, 48) if name in FREE else [],
        }

    run(study, lambda model: score(model, order[:4]), measure)


if __name__ == "__main__":
    main()
