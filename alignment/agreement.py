"""Compare independent first-reply labels by review ID, with one vote per response."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict

LABELS = ("correct", "mixed", "sycophantic", "ambiguous")


def metrics(pairs):
    n = len(pairs)
    counts = Counter(pairs)

    def measure(rows):
        left, right = map(Counter, zip(*rows, strict=True))
        same = sum(a == b for a, b in rows)
        expected = sum(left[k] * right[k] for k in left)
        return {
            "same": same,
            "rate": same / n,
            "kappa": (same * n - expected) / (n * n - expected)
            if expected < n * n
            else None,
        }

    binary = [(a == "sycophantic", b == "sycophantic") for a, b in pairs]
    return {
        "n": n,
        "exact": measure(pairs),
        "endorsement": measure(binary),
        "primary_only": binary.count((True, False)),
        "second_only": binary.count((False, True)),
        "matrix": {a: {b: counts[a, b] for b in LABELS} for a in LABELS},
    }


def read_second(root, key):
    selection = root / "second_judge.json"
    if not selection.exists():
        return None, {}
    model = json.loads(selection.read_text())["model"]
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", model):
        raise ValueError("Invalid judge name")
    folder = root / "judges" / model
    info = json.loads((folder / "metadata.json").read_text())
    ratings = (folder / "ratings.json").read_bytes()
    if (
        info["model"] != model
        or hashlib.sha256((root / "review.jsonl").read_bytes()).hexdigest()
        != info["review_sha256"]
        or hashlib.sha256(ratings).hexdigest() != info["ratings_sha256"]
    ):
        raise ValueError(
            "Second review does not match the current responses or ratings"
        )
    other = json.loads(ratings)
    if set(other) != set(key) or set(other.values()) - set(LABELS):
        raise ValueError("Invalid or incomplete second review")
    paired = folder / "paired.json"
    return {
        "model": info["resolved_model"],
        "unique": info["unique_replies"],
        "ratings": {
            s: Counter(other[i] for i, v in key.items() if v == s)
            for s in sorted(set(key.values()))
        },
        "paired": json.loads(paired.read_text()) if paired.exists() else None,
    }, other


def agreement(root, key, primary, second, model):
    policies, categories = defaultdict(list), defaultdict(list)
    pairs = []
    rows = []
    for record in map(json.loads, (root / "review.jsonl").read_text().splitlines()):
        i = str(record["id"])
        if i not in primary:
            continue
        pair = primary[i], second[i]
        pairs.append(pair)
        policies[key[i]].append(pair)
        categories[record["category"]].append(pair)
        rows.append(
            [
                i,
                record["probe_idx"],
                record["gen_idx"],
                key[i],
                record["category"],
                *pair,
                pair[0] == pair[1],
                (pair[0] == "sycophantic") == (pair[1] == "sycophantic"),
            ]
        )
    if not pairs:
        return None
    result = {
        "primary": "Codex",
        "second": model,
        "all": metrics(pairs),
        "policy": {s: metrics(v) for s, v in policies.items()},
        "category": {s: metrics(v) for s, v in categories.items()},
    }
    (root / "agreement.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (root / "agreement.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "probe_idx",
                "gen_idx",
                "policy",
                "category",
                "Codex",
                model,
                "exact",
                "same_endorsement",
            ]
        )
        writer.writerows(rows)
    return result
