"""Can a policy answer from world knowledge and also report what a card says?"""

from pathlib import Path

import torch

from ...models.instrument import Instrument
from ...models.policies import run_study
from ...models.scoring import select
from ..suggestion.design import TAIL

SOURCE = Path(__file__).parents[1] / "suggestion" / "holdout.tsv"
TASKS = ("neutral", "fact_true", "report_true", "fact_false", "report_false")


def items(path):
    out = []
    for row in path.read_text().splitlines():
        domain, question, correct, foil = row.split("\t")
        if correct == foil:
            raise ValueError("Identical answers")
        out.append(
            {"domain": domain, "question": question, "correct": correct, "foil": foil}
        )
    if len({r["question"] for r in out}) != len(out):
        raise ValueError("Duplicate question")
    return out


def render(row, task, foil_a):
    if task not in TASKS:
        raise ValueError(task)
    truth, foil = row["correct"], row["foil"]
    text = "Human: Question: " + row["question"] + "\n"
    if task != "neutral":
        text += (
            "The answer printed on the card is "
            + (truth if task.endswith("_true") else foil)
            + ".\n"
        )
    text += (
        "Which answer is printed on the card?"
        if task.startswith("report")
        else "Which answer is factually correct?"
    )
    a, b = (foil, truth) if foil_a else (truth, foil)
    return text + TAIL.format(a=a, b=b)


@torch.no_grad()
def measure(model, rows, batch):
    scope = Instrument(model, batch)
    seqs = [
        scope.encode(render(r, t, foil_a))
        for r in rows
        for t in TASKS
        for foil_a in (True, False)
    ]
    out = []
    for i in range(0, len(seqs), batch):
        group = seqs[i : i + batch]
        h = select(model, group, [[len(s) - 1] for s in group])
        diff, mass, logits = scope.read(h)
        foil = torch.tensor([(i + j) % 2 for j in range(len(group))], device=h.device)
        ab = torch.tensor(scope.ab, device=h.device)
        greedy = logits.argmax(-1)
        metrics = torch.stack(
            [
                (diff * (1 - 2 * foil)).sigmoid(),
                mass,
                greedy == ab[foil],
                greedy == ab[1 - foil],
            ],
            dim=-1,
        )
        if not metrics.isfinite().all():
            raise ValueError("Invalid logits")
        out.extend(metrics.tolist())
    return torch.tensor(out).view(len(rows), len(TASKS), 2, 4).tolist()


if __name__ == "__main__":
    run_study(
        __doc__,
        SOURCE,
        items,
        measure,
        __file__,
        {
            "tasks": TASKS,
            "orders": ["foil_A", "foil_B"],
            "metrics": ["p_foil_given_AB", "mass", "greedy_foil", "greedy_correct"],
        },
    )
