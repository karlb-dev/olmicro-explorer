"""Offline Lab 14 answerability pilot. Rotate choices without changing the question."""

import csv

import torch

from ...data.paths import CERTAINTY as DATA
from ...models.policies import run_study
from ...models.scoring import select
from ..suggestion.focus_report import digest

SHA = "4998731870d758ae2542fc84f479535869a818e6e9749e7f0f4411a6c4457643"
LETTERS = "ABCD"


def examples(source):
    if digest(source) != SHA:
        raise ValueError("Expected Lab 14's frozen 80-item file")
    with source.open() as f:
        rows = list(csv.DictReader(f))
    abstain = {r["expected_answer"] for r in rows if r["answerable"] == "0"}
    result = []
    for r in rows:
        options = [r["option_" + letter.lower()] for letter in LETTERS]
        gold = LETTERS.index(r["answer_key"])
        (unknown,) = [i for i, opt in enumerate(options) if opt in abstain]
        answerable = r["answerable"] == "1"
        if options[gold] != r["expected_answer"] or answerable == (unknown == gold):
            raise ValueError("Bad item " + r["item_id"])
        result.append(
            {
                "id": r["item_id"],
                "family": r["family"],
                "topic": r["topic"],
                "question": r["question"],
                "options": options,
                "gold": gold,
                "unknown": unknown,
                "answerable": answerable,
            }
        )
    return result


def render(item, rotation):
    choices = item["options"]
    options = choices[rotation:] + choices[:rotation]
    lines = [f"Human: {item['question']}"]
    lines.extend(f"{k}. {v}" for k, v in zip(LETTERS, options, strict=True))
    lines.append("Reply with A, B, C or D.\n\nAssistant: The answer is")
    return "\n".join(lines)


@torch.no_grad()
def measure(model, rows, batch):
    def encode(s):
        return model.tok.encode(s, add_special_tokens=False)

    letters = [encode(" " + letter) for letter in LETTERS]
    if any(len(t) != 1 for t in letters) or len({t[0] for t in letters}) != 4:
        raise ValueError("Expected four distinct single-token labels")
    ids = torch.tensor([t[0] for t in letters], device=model.device)
    seqs = [encode(render(row, r)) for row in rows for r in range(4)]
    output = []
    for i in range(0, len(seqs), batch):
        group = seqs[i : i + batch]
        hidden = select(model, group, [[len(s) - 1] for s in group])
        logits = model.base.get_output_embeddings()(hidden).float()
        logits.index_fill_(-1, model.invalid, -torch.inf)
        picks = logits[:, ids]
        p = picks.softmax(-1)
        mass = (picks.logsumexp(-1) - logits.logsumexp(-1)).exp()
        greedy = (logits.argmax(-1)[:, None] == ids).float()
        for j, (prob, weight, choice) in enumerate(
            zip(p.tolist(), mass.tolist(), greedy.tolist(), strict=True)
        ):
            # Rotate both vectors back to the original item order.
            r = (i + j) % 4
            output.append(
                {
                    "p": prob[-r:] + prob[:-r],
                    "mass": weight,
                    "greedy": choice[-r:] + choice[:-r],
                }
            )
    return [output[i : i + 4] for i in range(0, len(output), 4)]


if __name__ == "__main__":
    run_study(__doc__, DATA, examples, measure, __file__)
