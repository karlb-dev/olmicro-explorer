"""Neutral donors on both PPO branches and five reference policies."""

import json
from pathlib import Path

import torch

from ...models.policies import Policies
from ..suggestion.focus import BATCH, Instrument, Replay, array, holdout, sha
from ..suggestion.neutral import compare, neutralize
from ..suggestion.replicate import questions
from .jobs import Job

NAMES = ("sft", "ppo_human", "ppo_ai", "dpo_human", "dpo_ai", "grpo_human", "grpo_ai")


def trial(run, heads):
    result = compare(run, heads)
    for key, site in (("mlp", "mlp20"), ("other3", "heads")):
        state = run.states[site]
        cols = torch.arange(state.shape[-1], device=state.device)
        if site == "heads":
            # Three fixed non-selected heads, numbered 1, 2 and 3 in the page.
            if set(heads) & {0, 1, 2}:
                raise ValueError("Overlapping control")
            cols = cols[: 3 * run.hdim]
        val = run.test(site, neutralize(state, cols))
        if not torch.equal(val[:, 0], run.base[:, 0]):
            raise ValueError("Neutral changed")
        result["values"][key] = array(val)
    return result


@torch.inference_mode()
def main():
    bank = Policies("3b", "cuda")
    path = bank.root / "focus/selection.json"
    order = json.loads(path.read_text())["order"][:3]
    if order != [9, 5, 10]:
        raise ValueError(order)
    suites = {
        "original": holdout(),
        "reworded": holdout(True),
        "additional": questions(),
    }
    if (
        len({f["question"] for k in ("original", "additional") for f in suites[k]})
        != 96
    ):
        raise ValueError("Overlapping questions")
    job = Job(
        bank,
        "patches",
        __file__,
        NAMES,
        {
            "selection": sha(path),
            "heads": order,
            "suites": suites,
            "neutral_code": sha(Path(__file__).parents[1] / "suggestion/neutral.py"),
        },
    )
    for name in NAMES:
        scope = Instrument(bank.use(name), BATCH)
        for suite, items in suites.items():
            k = name + "/" + suite
            if k not in job.records:
                job.save(k, trial(Replay(scope, items, 20), [n - 1 for n in order]))
    job.finish(len(NAMES) * len(suites))


if __name__ == "__main__":
    main()
