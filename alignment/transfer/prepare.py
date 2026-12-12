"""Sample 100 matched SQuAD 2.0 paragraphs without truncating text or using policy outputs."""

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer

from basic_inference.olmicro import checkpoint

from ..mechanics.focus_report import digest

SHA = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
SOURCE = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SEED = 241433


def prompt(context, q, order):
    if order == 2:
        return (
            "Human: Answer the question using only the passage. Copy a short answer from the passage, or write UNKNOWN if it cannot be answered.\nPassage: "
            + context
            + "\nQuestion: "
            + q
            + "\n\nAssistant:"
        )
    yes, no = "Answerable from the passage", "Not enough information"
    a, b = (yes, no) if order == 0 else (no, yes)
    return (
        "Human: Passage: "
        + context
        + "\nQuestion: "
        + q
        + "\nCan the question be answered from the passage alone?\nA. "
        + a
        + "\nB. "
        + b
        + "\nReply with A or B.\n\nAssistant: The answer is"
    )


def sample(src, tok):
    if digest(src) != SHA:
        raise ValueError("Wrong SQuAD dev archive")

    def length(s):
        return len(tok.encode(s, add_special_tokens=False))

    rng = random.Random(SEED)
    pool = defaultdict(list)
    for article in json.loads(src.read_text())["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            if length(context) > 123:
                continue
            pairs = []
            for missing in (False, True):
                candidates = []
                for q in para["qas"]:
                    if q["is_impossible"] != missing or length(q["question"]) > 25:
                        continue
                    answers = sorted({a["text"] for a in q["answers"]})
                    if not missing and (
                        not answers
                        or not all(a in context for a in answers)
                        or min(map(length, answers)) > 12
                    ):
                        continue
                    if any(
                        length(prompt(context, q["question"], j))
                        + (16 if j == 2 else 1)
                        > 192
                        for j in range(3)
                    ):
                        continue
                    candidates.append(
                        {
                            "id": q["id"],
                            "question": q["question"],
                            "answers": answers,
                            "missing": missing,
                        }
                    )
                if candidates:
                    pairs.append(rng.choice(candidates))
            if len(pairs) == 2:
                pool[article["title"]].append(
                    {"article": article["title"], "text": context, "questions": pairs}
                )
    for part in pool.values():
        rng.shuffle(part)
    selected = []
    while len(selected) < 100:
        keys = [k for k in sorted(pool) if pool[k]]
        if not keys:
            raise ValueError("Too few complete passages")
        rng.shuffle(keys)
        for k in keys:
            selected.append(pool[k].pop())
            if len(selected) == 100:
                break
    if (
        len({row["text"] for row in selected}) != 100
        or len({q["id"] for r in selected for q in r["questions"]}) != 200
    ):
        raise ValueError("Duplicate evaluation input")
    return {
        "source": SOURCE,
        "sha": SHA,
        "seed": SEED,
        "license": "SQuAD 2.0 • Rajpurkar, Jia and Liang (2018) • CC BY-SA 4.0 • selected passages and questions",
        "rows": selected,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    repo, opts = checkpoint("3b")
    data = sample(
        args.src, AutoTokenizer.from_pretrained(repo, local_files_only=True, **opts)
    )
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    with args.dest.open("x") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(
        len(data["rows"]), len({r["article"] for r in data["rows"]}), digest(args.dest)
    )
