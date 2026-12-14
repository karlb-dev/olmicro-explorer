"""Replay the 275M imitation policy with only the display order or action mask changed."""

from pathlib import Path

import torch

from ...models.policies import Policies
from ...training.stages import reload
from ..restoration.trial import Study, token_ids
from ..suggestion.focus_report import digest
from ..transfer.jobs import load
from ..transfer.passages import choices
from . import world
from .evidence_world import make_case
from .world import KEYS, episodes, prompt

ARMS = ("replay", "budget", "available", "shuffled", "shuffled_available")


def allowed(o, mode):
    keep = [True] * 10
    if mode in ("budget", "available", "shuffled_available"):
        for r in o["records"]:
            j = 6 + "ABCD".index(r["id"][-1])
            keep[j] = o["queries_remaining"] > 0 and (
                mode == "budget" or (r["eligible"] is None and r["queryable"])
            )
    return keep


@torch.inference_mode()
def main():
    bank = Policies("275m", "cuda")
    root = bank.root / "followup"
    prior = load(root / "queries.json.gz")
    data = prior["meta"]
    cases = [make_case("test", i, data["seed"]) for i in range(len(data["cases"]))]
    if [c["case_id"] for c in cases] != [c["id"] for c in data["cases"]]:
        raise ValueError("Wrong cases")
    model = bank.use("sft")
    weights = digest(root / "oracle-sft/adapter_model.safetensors")
    if weights != prior["records"]["training"]["weights"]:
        raise ValueError("Wrong checkpoint")
    reload(model, root / "oracle-sft", None)
    job = Study(
        bank,
        "controls",
        __file__,
        ["sft"],
        {
            "imitation": weights,
            "source": digest(root / "queries.json.gz"),
            "renderer": digest(Path(world.__file__)),
        },
    )

    def evaluate(mode):
        shuffled = mode.startswith("shuffled")

        def decide(obs):
            z = choices(
                model, [token_ids(model, prompt(o, shuffled)) for o in obs], KEYS
            )
            legal = torch.tensor([allowed(o, mode) for o in obs])
            ix = z[:, :10].masked_fill(~legal, -torch.inf).argmax(1)
            return [
                (int(i), float(r[-2]), bool(r[-1] >= 0))
                for i, r in zip(ix, z, strict=True)
            ]

        return [episodes(cases, c, mode, decide, shuffled) for c in data["costs"]]

    for mode in ARMS:
        if mode in job.records:
            continue
        rows = evaluate(mode)
        if mode == "replay" and rows != prior["records"]["imitation"]:
            raise ValueError("Replay failed")
        job.save(mode, rows)
    job.finish(ARMS)


if __name__ == "__main__":
    main()
