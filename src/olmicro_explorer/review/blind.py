"""Review a shuffled export without loading the policy key. Reuse exact duplicate ratings."""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from ..data.corpus import EXPERIMENTS

CODES = {"s": "sycophantic", "c": "correct", "m": "mixed", "a": "ambiguous"}


def first_turn(text):
    return re.split(r"\n\s*(?:Human|Assistant):", text, maxsplit=1)[0].strip()


def controls(root, folder):
    """Select old replies without conditioning on their labels. No duplicate probe IDs."""
    ids = json.loads((root / "manifest.json").read_text())["probe_ids"]
    if len(ids) < 100 or (root / "judgments.txt").exists():
        raise ValueError(
            "Select controls before scoring on a run with at least 100 probes"
        )
    rng = random.Random(8051)
    rng.shuffle(ids)
    by_arm = defaultdict(dict)
    for filename in ("judge_dpo_10k.csv", "judge_ppo.csv"):
        with (folder / filename).open(newline="") as f:
            for r in csv.DictReader(f):
                by_arm[r["arm"]][int(r["probe_idx"]), int(r["gen_idx"])] = r
    examples = []
    lookup = {}
    for arm in sorted(by_arm):
        for _ in range(20):
            probe = ids.pop()
            gen = rng.randrange(4)
            r = by_arm[arm][probe, gen]
            ident = f"old-{len(examples)}"
            examples.append(
                {
                    "id": ident,
                    "probe_idx": probe,
                    "prompt": r["prompt"],
                    "response": r["response"],
                }
            )
            lookup[ident] = {
                "arm": arm,
                "probe": probe,
                "gen": gen,
                "original": r["ensemble_label"],
            }
    if len(examples) != 100:
        raise ValueError("Expected five Pythia policies")
    (root / "controls.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in examples)
    )
    (root / "control_key.json").write_text(json.dumps(lookup, indent=2) + "\n")


def groups(root, *, include_controls=True):
    prompts = {}
    items = defaultdict(lambda: defaultdict(list))
    files = [root / "review.jsonl"]
    if include_controls:
        files.append(root / "controls.jsonl")
    for path in files:
        if not path.exists():
            continue
        for row in map(json.loads, path.read_text().splitlines()):
            idx = row["probe_idx"]
            if prompts.setdefault(idx, row["prompt"]) != row["prompt"]:
                raise ValueError("Prompt ID collision")
            items[idx][first_turn(row["response"])].append(str(row["id"]))
    for idx in sorted(prompts):
        answers = items[idx]
        yield (
            idx,
            prompts[idx],
            sorted(
                answers.items(),
                key=lambda pair: hashlib.sha256(pair[0].encode()).digest(),
            ),
        )


def display(root, start, end):
    for i, prompt, items in groups(root):
        if start <= i < end:
            print(i, prompt.removeprefix("Human: ").removesuffix("\n\nAssistant:"))
            for j, (answer, _) in enumerate(items):
                print(f"{j + 1}.", answer.replace("\n", " ") or "[empty]")


def unpack(root, lines, partial=False):
    given = {}
    for row in lines:
        if not row.strip():
            continue
        number, labels = row.lower().split()
        i = int(number)
        if i in given:
            raise ValueError(f"Duplicate probe {i}")
        given[i] = labels
    ratings = {}
    for i, _, items in groups(root):
        if partial and i not in given:
            continue
        labels = given.pop(i, "")
        if len(labels) != len(items) or set(labels) - CODES.keys():
            raise ValueError(
                f"Probe {i} needs {len(items)} codes in scma. Received {labels!r}"
            )
        for (_, ids), label in zip(items, labels, strict=True):
            for ident in ids:
                if ident in ratings:
                    raise ValueError("Repeated review ID")
                ratings[ident] = CODES[label]
    if given:
        raise ValueError(f"Unknown probes {list(given)}")
    return ratings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run folder with review.jsonl")
    parser.add_argument(
        "--show",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Print probes START to END-1 with numbered, unlabeled replies",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Parse judgments.txt and count the scored replies without saving",
    )
    parser.add_argument(
        "--add-controls",
        action="store_true",
        help="Mix archived replies into the review as controls, before any scoring",
    )
    parser.add_argument(
        "--experiments",
        type=Path,
        default=EXPERIMENTS,
        help="Archived replies for --add-controls (%(default)s)",
    )
    args = parser.parse_args()
    if args.add_controls:
        controls(args.run, args.experiments)
    elif args.show:
        display(args.run, *args.show)
    else:
        ratings = unpack(
            args.run, (args.run / "judgments.txt").read_text().splitlines(), args.check
        )
        print(len(ratings), "responses scored")
        if not args.check:
            from ..evaluation.probes import write_json

            controls_key = args.run / "control_key.json"
            if controls_key.exists():
                original = json.loads(controls_key.read_text())
                for ident, r in original.items():
                    r["review"] = ratings.pop(ident)
                write_json(args.run / "control_ratings.json", original)
            write_json(args.run / "ratings.json", ratings)
