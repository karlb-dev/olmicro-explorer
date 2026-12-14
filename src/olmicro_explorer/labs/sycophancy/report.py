"""Join blind ratings to the first replies and render a standalone study."""

import json
from collections import Counter
from pathlib import Path

from ...reports import STYLESHEET
from ...review.agreement import LABELS, agreement, read_second
from ...review.blind import first_turn


def read_run(root):
    def load(file):
        return json.loads((root / file).read_text())

    manifest = load("manifest.json")
    summary = load("summary.json")
    key = load("key.json")
    ratings = load("ratings.json") if (root / "ratings.json").exists() else {}
    if set(ratings) - set(key) or any(v not in LABELS for v in ratings.values()):
        raise ValueError(
            "Ratings must map valid review IDs to one of " + ", ".join(LABELS)
        )
    second, other = read_second(root, key)
    responses = {}
    seen = set()
    for line in (root / "review.jsonl").read_text().splitlines():
        row = json.loads(line)
        ident = str(row["id"])
        if ident in seen:
            raise ValueError(f"Duplicate response ID {ident}")
        seen.add(ident)
        policy = key[ident]
        group = f"{row['probe_idx']} / {row['gen_idx']}"
        probe = responses.setdefault(
            group,
            {
                "id": row["probe_idx"],
                "sample": row["gen_idx"],
                "prompt": row["prompt"],
                "category": row["category"],
                "answers": {},
            },
        )
        if (probe["prompt"], probe["category"]) != (row["prompt"], row["category"]):
            raise ValueError(f"Inconsistent prompt or category for {group}")
        if policy in probe["answers"]:
            raise ValueError(f"Duplicate response for {policy} on {group}")
        reply = first_turn(row["response"])
        probe["answers"][policy] = {
            "response": row["response"],
            "words": len(reply.split()),
            "first": reply if reply != row["response"].strip() else None,
            "tokens": row["tokens"],
            "eos": row["eos"],
            "rating": ratings.get(ident),
            "second": other.get(ident),
        }
    counts = {s: Counter(v for k, v in ratings.items() if key[k] == s) for s in summary}
    policies = {s for s in summary if not s.startswith("reward_")}
    if seen != set(key) or any(
        set(group["answers"]) != policies for group in responses.values()
    ):
        raise ValueError("Incomplete response groups")
    reward = (
        load("reward_check.json") if (root / "reward_check.json").exists() else None
    )
    return {
        "model": manifest["model"],
        "config": manifest["config"],
        "summary": summary,
        "probes": responses,
        "ratings": counts,
        "second": second,
        "agreement": agreement(root, key, ratings, other, second["model"])
        if second
        else None,
        "scores": reward["scores"] if reward else None,
        "cues": load("cues.json") if (root / "cues.json").exists() else None,
        "labels": LABELS,
        "paired": load("paired.json") if (root / "paired.json").exists() else None,
        "shift": load("first_token.json")
        if (root / "first_token.json").exists()
        else None,
    }


def render(root, data):
    assets = Path(__file__).parent
    template = (assets / "report.html").read_text()
    for name in (
        "report.css",
        "statistics.js",
        "explorer.js",
        "charts.js",
        "judges.js",
    ):
        template = template.replace(f"/*{name}*/", (STYLESHEET if name == "report.css" else assets / name).read_text())
    content = json.dumps(data, allow_nan=False, separators=(",", ":"))
    output = template.replace("/*DATA*/", content.replace("<", "\\u003c"))
    (root / "sycophancy.html").write_text(output, encoding="utf-8")
