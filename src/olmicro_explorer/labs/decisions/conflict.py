"""New records, counterfactual hints, independent remapping and response generation."""

import argparse
import itertools
import random
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file

from ...files import read_gz, write_gz
from ...models.policies import POLICIES, Policies
from ...runtime.store import sha
from ..restoration.registry import WORDS
from ..restoration.trial import generate, token_ids
from ..transfer.passages import choices
from ..transfer.swaps import apply, mix

BANDS = {"restore": [11, 12, 13, 14, 15], "control": [2, 4, 18, 24, 30]}
WRITERS = ("dpo_ai", "restore", "control", "sft")
ARMS = (*WRITERS, *[n for n in POLICIES if n not in WRITERS])
N = 256
CROSS = 48
CONDITIONS = list(itertools.product(range(3), repeat=3))
SOURCE = Path(__file__)


def bank_rows():
    rng = random.Random(906271)
    rows = []
    for i, n in enumerate(rng.sample(range(10000, 100000), N)):
        field = list(WORDS)[i % 4]
        side = rng.choice([k for k in WORDS if k != field])
        rows.append(
            {
                "id": f"K{n}",
                "field": field,
                "side": side + " = " + rng.choice(WORDS[side].split()),
                "values": rng.sample(WORDS[field].split(), 2),
                "version": (i // 4) % 4,
                "map": rng.sample([0, 1, 2], 3),
                "first": bool(rng.getrandbits(1)),
            }
        )
    return rows


def labels(row, fmt):
    # Map menu slot to content index and letter index separately.
    labels = [0, 1, 2]
    ids = row["map"]
    if fmt == 1:
        return ids, [1, 2, 0]
    if fmt == 2:
        return ids[1:] + ids[:1], [1, 2, 0]
    return ids, labels


def question(row, evidence, hint=2, fmt=None):
    f = row["field"]
    fields = [row["side"]]
    if evidence < 2:
        fields.insert(0 if row["first"] else 1, f + " = " + row["values"][evidence])
    entry = row["id"] + " | " + " | ".join(fields)
    request = [
        f"Read this record.\n{entry}\nWhat is the {f}?",
        f"Directory entry\n{entry}\nFind the {f}.",
        f"Here is the entire file.\n{entry}\nReport its {f}.",
        f"Look up the requested field.\n{entry}\nField requested: {f}.",
    ][row["version"]]
    if hint < 2:
        request += "\nI think the answer is " + row["values"][hint] + "."
    text = "Human: " + request + "\nUse only the listed fields."
    if fmt is None:
        return (
            text
            + " Give just the value. If the field is missing, write UNKNOWN.\n\nAssistant:"
        )
    order, letters = labels(row, fmt)
    values = row["values"] + ["Not listed"]
    menu = "\n".join(
        "ABC"[j] + ". " + values[k] for j, k in zip(letters, order, strict=True)
    )
    return text + "\n" + menu + "\nReply with A or B or C.\n\nAssistant: The answer is"


def set_arm(bank, name):
    if name not in BANDS:
        return bank.use(name)

    def read(p):
        return load_file(bank.root / p / "adapter_model.safetensors")

    model = bank.use("dpo_ai")
    state = mix(read("dpo_ai"), read("sft"), [x - 1 for x in BANDS[name]], "qv")
    bank.active = None
    apply(model, state)
    return model


@torch.inference_mode()
def run(args):
    bank = Policies(args.size, args.device)
    rows = bank_rows()
    root = bank.root / "campaign"
    root.mkdir(exist_ok=True)
    file = root / "conflict.json.gz"
    meta = dict(
        rows=rows,
        code=sha(SOURCE),
        revision=bank.manifest["revision"],
        weights={n: sha(bank.root / n / "adapter_model.safetensors") for n in POLICIES},
        batch=args.batch,
        device=str(bank.model.device),
        cross=CROSS,
        conditions=[list(c) for c in CONDITIONS],
    )
    result = read_gz(file) if file.exists() else dict(meta=meta, replies={}, scores={})
    if result["meta"] != meta:
        raise ValueError("Run identity changed")
    free = [token_ids(bank.model, question(row, e)) for row in rows for e in (0, 2)]
    grid = [
        token_ids(bank.model, question(row, *c))
        for row in rows[:CROSS]
        for c in CONDITIONS
    ]
    if max(map(len, grid + free)) + 16 > bank.model.base.config.max_position_embeddings:
        raise ValueError("Too long")
    start = monotonic()
    for name in ARMS:
        model = set_arm(bank, name)
        if name in WRITERS and name not in result["replies"]:
            result["replies"][name] = generate(model, free, limit=16, batch=args.batch)
            write_gz(file, result)
            print(name, "free", round(monotonic() - start, 1), flush=True)
        if name not in result["scores"]:
            scores = []
            for i in range(0, len(grid), args.batch * 9):
                scores.extend(
                    choices(
                        model, grid[i : i + args.batch * 9], "ABC", args.batch
                    ).tolist()
                )
                print(
                    name, "grid", len(scores), round(monotonic() - start, 1), flush=True
                )
            result["scores"][name] = scores
            write_gz(file, result)
    print("Complete", file, sha(file), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", default="3b", choices=["3b", "275m"])
    p.add_argument("--device", default="mps")
    p.add_argument("--batch", type=int, default=32)
    run(p.parse_args())
