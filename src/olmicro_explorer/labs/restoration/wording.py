"""Exploratory follow-up to registry free text, matched within observation."""

from pathlib import Path

import torch

from ...models.policies import Policies
from ..suggestion.focus_report import digest
from ..transfer.passages import choices
from . import registry
from .trial import Study, generate, run, token_ids

NAMES = ("sft", "dpo_ai", "half", "restore", "joint")
CONDITIONS = ("literal", "plain", "prefix", "reworded")


def question(row, missing, condition):
    full = registry.prompt(row, missing, int(condition == "reworded"))
    if condition == "plain":
        return (
            full.split("\nGive only")[0] + "\nGive only the field value.\n\nAssistant:"
        )
    if condition == "prefix":
        return full + " The answer is"
    return full


@torch.inference_mode()
def main():
    bank = Policies("3b", "cuda")
    rows = registry.make_rows()
    job = Study(
        bank,
        "wording",
        __file__,
        ["sft", "dpo_ai"],
        {
            "rows": rows,
            "conditions": list(CONDITIONS),
            "bank": digest(Path(registry.__file__)),
            "max_new_tokens": 32,
        },
    )
    seqs = [
        token_ids(bank.model, question(r, m, c))
        for c in CONDITIONS
        for r in rows
        for m in (False, True)
    ]
    if max(map(len, seqs)) + 32 > 192:
        raise ValueError("Long prompt")

    def measure(model, name):
        return {"replies": generate(model, seqs, 32)}

    run(job, lambda model: choices(model, seqs[:12], "ABC"), measure, NAMES)


if __name__ == "__main__":
    main()
