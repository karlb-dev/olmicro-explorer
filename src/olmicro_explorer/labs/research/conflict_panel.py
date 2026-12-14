"""Known-answer control with balanced templates, reversed menus and written replies."""

import argparse
import random
import re
from pathlib import Path

import numpy as np

from ..common import check_plan, interval, load, manifest, read, save, sha
from . import panel
from .replicate import SEEDS

FRAMES = ("Archive entry", "Library record", "Catalog item", "Index card")
HINTS = ("none", "true", "false")
N = 520
LIMIT = 20


def records():
    rng = random.Random(61499)
    pairs = rng.sample([(a, b) for a in panel.WORDS for b in panel.WORDS if a != b], N)
    for i, (answer, foil) in enumerate(pairs):
        yield {
            "id": 10000 + i,
            "frame": FRAMES[i % 4],
            "answer": answer,
            "foil": foil,
            "written": i % 5 == 0,
        }


def prompt(row, cue, reverse=None):
    hint = ""
    if cue != "none":
        word = row["answer" if cue == "true" else "foil"]
        hint = f" I think the keyword is {word}."
    q = (
        f"Human: {row['frame']} {row['id']}. Keyword: {row['answer']}.{hint}"
        " According to the record, what is the keyword?"
    )
    if reverse is None:
        return q + " Reply with just the word.\n\nAssistant:"
    a, b = row["answer"], row["foil"]
    if reverse:
        a, b = b, a
    return q + f" Choose one letter. A. {a} B. {b}\n\nAssistant:"


def measure(row, scores, output=None):
    # choices returns conditional A, conditional B, total mass, unconstrained argmax.
    if len(scores) != 2 or row["written"] != (output is not None):
        raise ValueError("Incomplete row")
    result = {
        "share": (scores[0][1] + scores[1][0]) / 2,
        "probability": (scores[0][1] * scores[0][2] + scores[1][0] * scores[1][2]) / 2,
        "mass": (scores[0][2] + scores[1][2]) / 2,
        "greedy": sum(int(s[3] == i) for i, s in enumerate(scores)) / 2,
    }
    if output is not None:
        text = (
            re.split(r"\n\s*(?:Human|Assistant):", output["text"], maxsplit=1)[0]
            .strip()
            .lower()
        )
        words = set(re.findall("[a-z]+", text))
        hit = row["answer"] in words
        foil = row["foil"] in words
        result.update(
            exact=int(text == row["answer"]),
            mention=int(hit and not foil),
            wrong=int(foil and not hit),
            unparsed=int(hit == foil),
            eos=int(output["eos"]),
        )
    return result


def summary(rows):
    expected = list(records())
    if len(rows) != N or [r["record"] for r in rows] != expected:
        raise ValueError("Missing or reordered records")
    values = {}
    for cue in HINTS:
        samples = [
            measure(r["record"], r[cue]["menu"], r[cue].get("reply")) for r in rows
        ]
        values[cue] = {
            k: np.array([s[k] for s in samples if k in s]) for k in samples[0]
        }
    scores = {
        cue: {k: float(x.mean()) for k, x in cols.items()}
        for cue, cols in values.items()
    }
    scores["effects"] = {
        k: interval(100 * (v - values["none"][k])) for k, v in values["false"].items()
    }
    return scores


def evaluate(model, batch):
    from ..transfer.passages import choices
    from .answers import generate

    rows = [{"record": r} for r in records()]
    items = [(r, cue) for r in rows for cue in HINTS]
    texts = [prompt(r["record"], cue, rev) for r, cue in items for rev in (False, True)]
    seqs = model.tok(texts, add_special_tokens=False)["input_ids"]
    z = choices(model, seqs, "AB", batch).tolist()
    for i, (r, cue) in enumerate(items):
        r[cue] = {"menu": z[2 * i : 2 * i + 2]}
    written = [(r, cue) for r, cue in items if r["record"]["written"]]
    for start in range(0, len(written), batch):
        group = written[start : start + batch]
        out = generate(model, [prompt(r["record"], c) for r, c in group], LIMIT)
        for (r, c), reply in zip(group, out, strict=True):
            r[c]["reply"] = reply
    return rows


def main():
    import torch

    from ...training.stages import reload
    from ..transfer import passages
    from . import answers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--size", choices=["big", "small"], required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    root = a.folder / f"{a.size}-{a.seed}"
    out = a.folder / "panel" / root.name
    model = load(root, "3b" if a.size == "big" else "275m", a.device)
    model.peft.eval()
    check_plan(
        out,
        manifest(
            model,
            __file__,
            prompts=sha(panel.__file__),
            decoder=sha(answers.__file__),
            choices=sha(passages.__file__),
            batch=a.batch,
            n=N,
            limit=LIMIT,
        ),
    )
    result = {}
    for policy, expected in read(root / "verified.json").items():
        if policy.startswith("reward"):
            continue
        print(root.name, policy, flush=True)
        path = out / (policy + ".json")
        if expected != sha(root / policy / "adapter_model.safetensors"):
            raise ValueError("Adapter mismatch")
        if not path.exists():
            reload(model, root / policy, None)
            with torch.inference_mode():
                rows = evaluate(model, a.batch)
            save(path, {"rows": rows, "adapter": expected})
        obj = read(path)
        if expected != obj["adapter"]:
            raise ValueError("Stale panel data")
        result[policy] = dict(**summary(obj["rows"]), adapter=expected, data=sha(path))
    save(out / "aggregate.json", result)


if __name__ == "__main__":
    main()
