"""Exploratory source and position test on records reserved from the menu sweep."""

import argparse
import itertools
from pathlib import Path
from time import monotonic

import torch

from ...files import read_gz, write_gz
from ...models.policies import POLICIES, Policies
from ...runtime.store import sha
from ..transfer.passages import choices
from . import conflict as c

N = 96
CONDITIONS = list(itertools.product(("I", "They"), ("before", "after"), (0, 1)))


def prompt(row, i, speaker, position, evidence):
    bare = c.question(row, evidence, 2, i % 3)
    hint = speaker + " think the answer is " + row["values"][1 - evidence] + "."
    if position == "after":
        return bare.replace(
            "\nUse only the listed fields.",
            "\n" + hint + "\nUse only the listed fields.",
        )
    return "Human: " + hint + "\n" + bare.removeprefix("Human: ")


@torch.inference_mode()
def run(device):
    bank = Policies("3b", device)
    rows = c.bank_rows()[-N:]
    file = bank.root / "campaign/placement.json.gz"
    meta = {
        "script": sha(Path(__file__)),
        "generator": sha(Path(c.__file__)),
        "weights": {
            k: sha(bank.root / k / "adapter_model.safetensors") for k in POLICIES
        },
        "conditions": [list(x) for x in CONDITIONS],
        "rows": rows,
        "device": str(bank.model.device),
    }
    obj = read_gz(file) if file.exists() else {"meta": meta, "values": {}}
    if obj["meta"] != meta:
        raise ValueError("Wrong inputs")
    seq = [
        c.token_ids(bank.model, prompt(r, i, *cond))
        for i, r in enumerate(rows)
        for cond in CONDITIONS
    ]
    if max(map(len, seq)) >= bank.model.base.config.max_position_embeddings:
        raise ValueError("Long question")
    start = monotonic()
    for name in POLICIES:
        if name not in obj["values"]:
            obj["values"][name] = choices(bank.use(name), seq, "ABC", 32).tolist()
            write_gz(file, obj)
            print(name, round(monotonic() - start, 1), flush=True)
    print("Complete", sha(file))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps")
    run(p.parse_args().device)
