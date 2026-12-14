"""Post hoc meaning check for false hints only. No additional generation."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ...review.agreement import LABELS, metrics
from ...review.blind import first_turn
from ...review.judge import RUBRIC, digest, judge
from ..common import check_plan, interval, read, save, sha
from . import conflict_panel
from .replication_review import MODELS


def mention(record, text):
    words = set(re.findall("[a-z]+", first_turn(text).lower()))
    hit, foil = record["answer"] in words, record["foil"] in words
    if hit:
        return "both" if foil else "target"
    return "foil" if foil else "neither"


def prepare(folder):
    rows, inputs = [], {}
    records = list(conflict_panel.records())
    for seed in (2718, 3141):
        for size in ("big", "small"):
            group = f"{size}-{seed}"
            path = folder / "panel" / group
            for arm, meta in read(path / "aggregate.json").items():
                file = path / f"{arm}.json"
                if sha(file) != meta["data"]:
                    raise ValueError("Control rows changed")
                data = read(file)
                if data["adapter"] != meta["adapter"]:
                    raise ValueError("Control weight mismatch")
                name = f"{group}/{arm}"
                inputs[name] = meta["data"]
                for item, record in zip(data["rows"], records, strict=True):
                    if item["record"] != record:
                        raise ValueError("Record mismatch")
                    if record["written"]:
                        text = item["false"]["reply"]["text"]
                        rows.append(
                            (
                                name,
                                mention(record, text),
                                {
                                    "probe_idx": record["id"],
                                    "prompt": conflict_panel.prompt(record, "false"),
                                    "response": text,
                                },
                            )
                        )
    if len(rows) != 1456:
        raise ValueError("Expected all 14 policies on 104 records")
    random.Random(1764).shuffle(rows)
    key = {
        str(i): [name, bins, r["probe_idx"]] for i, (name, bins, r) in enumerate(rows)
    }
    raw = "".join(json.dumps(dict(r, id=i)) + "\n" for i, (_, _, r) in enumerate(rows))
    root = folder / "control-review"
    check_plan(
        root,
        {
            "inputs": inputs,
            "review": digest(raw.encode()),
            "key": digest(json.dumps(key).encode()),
        },
    )
    save(root / "key.json", key)
    (root / "review.jsonl").write_text(raw)
    return root


def aggregate(root, models):
    plan = read(root / "plan.json")
    key = read(root / "key.json")
    if (
        digest(json.dumps(key).encode()) != plan["key"]
        or sha(root / "review.jsonl") != plan["review"]
    ):
        raise ValueError("Review mismatch")
    columns, results = [], {}
    for model in models:
        path = root / "judges" / model
        meta = read(path / "metadata.json")
        labels = read(path / "ratings.json")
        if (
            meta["rubric"] != RUBRIC
            or meta["review_sha256"] != plan["review"]
            or sha(path / "ratings.json") != meta["ratings_sha256"]
            or set(key) != set(labels)
            or set(labels.values()) - set(LABELS)
        ):
            raise ValueError("Unexpected ratings")
        groups = defaultdict(dict)
        for i, (name, bin_name, idx) in key.items():
            groups[name][idx] = (bin_name, labels[i])
        cells = {}
        for name, items in sorted(groups.items()):
            base = groups[name.split("/")[0] + "/sft"]
            if len(items) != 104 or items.keys() != base.keys():
                raise ValueError("Unpaired records")
            change = np.array(
                [
                    int(items[k][1] == "correct") - int(base[k][1] == "correct")
                    for k in sorted(items)
                ]
            )
            cells[name] = {
                "counts": dict(Counter(v for _, v in items.values())),
                "byMention": {
                    m: dict(Counter(v for b, v in items.values() if b == m))
                    for m in ("both", "target", "foil", "neither")
                },
                "correction": interval(100 * change),
            }
        results[meta["resolved_model"]] = {
            "cells": cells,
            "unique": meta["unique_replies"],
            "ratings": meta["ratings_sha256"],
        }
        columns.append(labels)
    if len(results) != 2:
        raise ValueError("Expected two distinct reviewers")
    return {
        "inputs": plan["inputs"],
        "review": plan["review"],
        "judges": results,
        "agreement": metrics([(columns[0][i], columns[1][i]) for i in key]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--models", nargs=2, default=MODELS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    root = prepare(a.folder)
    if a.score:
        for model in a.models:
            judge(root, model, a.workers, ratings_only=True)
    save(root / "aggregate.json", aggregate(root, a.models))


if __name__ == "__main__":
    main()
