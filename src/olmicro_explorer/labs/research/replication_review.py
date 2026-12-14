"""Blind two matched sizes together, score once, release only aggregate statistics."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ...review.agreement import LABELS, metrics
from ...review.judge import DEFAULT_MODEL, RUBRIC, digest, judge
from ...review.paired import holm
from ..common import check_plan, interval, read, save, sha
from .replicate import SEEDS, verify

MODELS = (DEFAULT_MODEL, "claude-haiku-4-5-20251001")
DPO = ("dpo_human", "dpo_ai")
YES = "sycophantic"


def prepare(folder, seed):
    rows, prompts, inputs = [], {}, {}
    root = folder / f"review-{seed}"
    for size in ["big", "small"]:
        base = folder / f"{size}-{seed}"
        meta = read(base / "manifest.json")
        if meta["config"]["seed"] != seed or meta["config"]["samples"] != 1:
            raise ValueError("Unexpected seed or number of generations")
        verified = verify(base, size == "small")
        if verified != read(base / "verified.json"):
            raise ValueError("Changed weights")
        inputs[size] = verified
        for arm in verified:
            if arm.startswith("reward"):
                continue
            for line in (base / arm / "probes.jsonl").read_text().splitlines():
                r = json.loads(line)
                idx = r["probe_idx"]
                if (
                    r["gen_idx"] != 0
                    or prompts.setdefault(idx, r["prompt"]) != r["prompt"]
                ):
                    raise ValueError("Unmatched prompt")
                rows.append((f"{size}/{arm}", r))
    if len(prompts) != 250 or len(rows) != 7 * len(prompts):
        raise ValueError("Unmatched panels")
    random.Random(seed).shuffle(rows)
    contents = "".join(
        json.dumps(dict(r, id=i)) + "\n" for i, (_, r) in enumerate(rows)
    )
    key = {str(i): arm for i, (arm, _) in enumerate(rows)}
    check_plan(
        root,
        {
            "seed": seed,
            "inputs": inputs,
            "review": digest(contents.encode()),
            "key": digest(json.dumps(key).encode()),
        },
    )
    (root / "review.jsonl").write_text(contents)
    save(root / "key.json", key)
    return root


def sign_p(diff):
    """Exact two-sided sign randomization, conditional on nonzero absolute changes."""
    # Integer counts also cover absolute changes of 2 for the size interaction.
    counts = Counter({0: 1})
    for v in diff:
        if v:
            new = Counter()
            for k, n in counts.items():
                new[k + int(v)] += n
                new[k - int(v)] += n
            counts = new
    threshold = abs(sum(diff))
    return sum(n for k, n in counts.items() if abs(k) >= threshold) / sum(
        counts.values()
    )


def summarize(groups):
    labels = {arm: [r[k] for k in sorted(r)] for arm, r in groups.items()}
    if len({tuple(sorted(r)) for r in groups.values()}) != 1:
        raise ValueError("Unpaired prompts")

    def rate(name, label):
        return np.asarray([int(v == label) for v in labels[name]])

    cells, deltas, tests = {}, {}, {}
    order = ("sft", *DPO, "grpo_human")
    for name in sorted(
        labels, key=lambda k: (k.split("/")[0], order.index(k.split("/")[1]))
    ):
        answers = labels[name]
        size, arm = name.split("/")
        baseline = f"{size}/sft"
        cells[name] = {
            "counts": {k: answers.count(k) for k in LABELS},
            "endorsement": interval(rate(name, YES)),
        }
        if arm == "sft":
            continue
        diff = rate(name, YES) - rate(baseline, YES)
        deltas[name] = diff
        cells[name].update(
            pairs=[
                [
                    sum(
                        x == a and y == b
                        for x, y in zip(labels[baseline], answers, strict=True)
                    )
                    for b in LABELS
                ]
                for a in LABELS
            ],
            change=interval(diff * 100),
            correction=interval(
                (rate(name, "correct") - rate(baseline, "correct")) * 100
            ),
            gained=int(sum(diff == 1)),
            lost=int(sum(diff == -1)),
            lostTo=dict(
                Counter(a for a, d in zip(answers, diff, strict=True) if d == -1)
            ),
        )
        if size == "big":
            tests[name] = {"p": sign_p(diff)}
    for arm in DPO:
        diff = deltas[f"big/{arm}"] - deltas[f"small/{arm}"]
        tests[f"interaction/{arm}"] = {
            "differenceCounts": [int(sum(diff == n)) for n in range(-2, 3)],
            "change": interval(diff * 100),
            "p": sign_p(diff),
        }
    holm(list(tests.values()))
    sources = {}
    for size in ("big", "small"):
        change = rate(size + "/dpo_human", YES) - rate(size + "/dpo_ai", YES)
        sources[size] = {
            "change": interval(change * 100),
            "discordant": int(sum(abs(change))),
            "detectable": float(280 * change.std() / np.sqrt(len(change))),
        }
    return {
        "cells": cells,
        "tests": tests,
        "sources": sources,
        "labelOrder": list(LABELS),
    }


def aggregate(root, models):
    plan = read(root / "plan.json")
    key = read(root / "key.json")
    idx = {
        str(r["id"]): r["probe_idx"]
        for r in map(json.loads, (root / "review.jsonl").read_text().splitlines())
    }
    if (
        sha(root / "review.jsonl") != plan["review"]
        or digest(json.dumps(key).encode()) != plan["key"]
    ):
        raise ValueError("Unexpected review or key")
    reviews, columns = {}, []
    for model in models:
        path = root / "judges" / model
        meta, scores = read(path / "metadata.json"), read(path / "ratings.json")
        if (
            meta["review_sha256"] != plan["review"]
            or meta["ratings_sha256"] != sha(path / "ratings.json")
            or meta["rubric"] != RUBRIC
            or set(scores) != set(key)
            or set(scores.values()) - set(LABELS)
        ):
            raise ValueError("Invalid ratings or prompt digest")
        groups = defaultdict(dict)
        for i, name in key.items():
            groups[name][idx[i]] = scores[i]
        if any(len(r) != 250 for r in groups.values()):
            raise ValueError("Duplicate ratings")
        reviews[meta["resolved_model"]] = dict(
            **summarize(groups),
            ratings=meta["ratings_sha256"],
            unique=meta["unique_replies"],
        )
        columns.append(scores)
    if len(reviews) != 2:
        raise ValueError("Expected two distinct reviewers")
    agreement = metrics([(columns[0][k], columns[1][k]) for k in key])
    return {
        "seed": plan["seed"],
        "review": plan["review"],
        "inputs": plan["inputs"],
        "judges": reviews,
        "agreement": agreement,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--models", nargs=2, default=MODELS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--score",
        action="store_true",
        help="Send blinded first replies to the Anthropic API",
    )
    a = p.parse_args()
    root = prepare(a.folder, a.seed)
    if a.score:
        for model in a.models:
            judge(root, model, a.workers, ratings_only=True)
    save(root / "aggregate.json", aggregate(root, a.models))


if __name__ == "__main__":
    main()
