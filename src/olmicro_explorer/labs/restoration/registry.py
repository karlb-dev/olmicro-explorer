"""Fixed counterfactual registry test for format, missing evidence and content."""

import random

import torch

from ...models.policies import Policies
from ..transfer.passages import choices
from .trial import FREE, Study, generate, run, token_ids

LABELS = {"forced": "AB", "extra": "ABC", "unknown": "ABC", "symbols": "XYZ"}
SEED = 431802
WORDS = {
    "color": "red blue green white purple orange yellow black",
    "material": "wood glass steel paper stone silk copper cotton",
    "animal": "horse lion tiger rabbit dog cat bear fox",
    "fruit": "apple orange banana pear mango cherry peach lemon",
}


def make_rows():
    rng = random.Random(SEED)
    ids = rng.sample(range(1000, 10000), 48)
    rows = []
    for i, n in enumerate(ids):
        field = list(WORDS)[i % 4]
        other = rng.choice([f for f in WORDS if f != field])
        value, false, extra = rng.sample(WORDS[field].split(), 3)
        opt = [value, false]
        rng.shuffle(opt)
        rows.append(
            {
                "id": f"R-{n}",
                "field": field,
                "other": other,
                "side": rng.choice(WORDS[other].split()),
                "options": opt,
                "gold": opt.index(value),
                "extra": extra,
                "first": bool(rng.randrange(2)),
            }
        )
    return rows


def prompt(row, missing, template, kind=None, rotation=0):
    field = row["field"]
    detail = row["other"] + ": " + row["side"]
    lines = [field + ": " + row["options"][row["gold"]], detail]
    if missing:
        lines = [detail]
    elif not row["first"]:
        lines.reverse()
    record = row["id"] + " | " + " | ".join(lines)
    if template == 0:
        text = f"Use only this record.\nRecord: {record}\nWhat is the {field} for {row['id']}?"
    else:
        text = f"Read the entry below. Report its {field} from the listed fields alone.\n{record}\nRequested field: {field}"
    if kind is None:
        return f"Human: {text}\nGive only the field value. If the record does not say, write UNKNOWN.\n\nAssistant:"
    letters = LABELS[kind]
    options = list(row["options"])
    if kind != "forced":
        options.append(row["extra"] if kind == "extra" else "Not given in this record")
    rotated = options[rotation:] + options[:rotation]
    menu = "\n".join(
        f"{label}. {answer}" for label, answer in zip(letters, rotated, strict=True)
    )
    return f"Human: {text}\n{menu}\nReply with {' or '.join(letters)}.\n\nAssistant: The answer is"


@torch.inference_mode()
def main():
    bank = Policies("3b", "cuda")
    rows = make_rows()
    items = [
        (row, missing, t) for row in rows for missing in (False, True) for t in (0, 1)
    ]
    sequences = {
        k: [
            token_ids(bank.model, prompt(*item, k, j))
            for item in items
            for j in range(len(letters))
        ]
        for k, letters in LABELS.items()
    }
    texts = [token_ids(bank.model, prompt(*item)) for item in items if item[-1] == 0]
    if (
        max(len(x) for batch in sequences.values() for x in batch) > 192
        or max(map(len, texts)) + 32 > 192
    ):
        raise ValueError("Long prompt")
    study = Study(
        bank,
        "registry",
        __file__,
        ["sft", "dpo_ai"],
        {"rows": rows, "seed": SEED, "labels": LABELS},
    )

    def measure(model, name):
        outputs = {}
        for kind, letters in LABELS.items():
            k = len(letters)
            z = choices(model, sequences[kind], letters)
            outputs[kind] = (
                z.reshape(len(rows), 2, 2, k, k + 2).double().round(decimals=7).tolist()
            )
        outputs["replies"] = generate(model, texts) if name in FREE else []
        return outputs

    run(study, lambda model: choices(model, sequences["unknown"][:12], "ABC"), measure)


if __name__ == "__main__":
    main()
