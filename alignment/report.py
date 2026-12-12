"""Rebuild an offline comparison from the run directory, optionally with blind ratings."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .agreement import LABELS, agreement, read_second
from .blind import first_turn


def report(root):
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
    data = {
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
    # Inline the assets to keep the report portable, including under file://.
    assets = Path(__file__).parent
    template = (assets / "report.html").read_text()
    link = ""
    if (root / "reward_lab/holdout.json.gz").exists():
        from .reward_lab.analysis import build as build_rewards

        data["reward_lab"] = build_rewards(root, data)
        link = '<a class="button" href="rewards.html">Reward lab ↗</a>'
    if (root / "mechanics").is_dir():
        from .mechanics.report import build

        if build(root):
            link += (
                '<a class="button" href="mechanics.html">Layers &amp; steering ↗</a>'
            )
            if (root / "focus/traces.json.gz").exists():
                from .mechanics.inspector import build as build_inspector

                data["inspector"] = build_inspector(root, data)
                link += '<a class="button" href="inspector.html">Token inspector ↗</a>'
    transfer = False
    if (root / "transfer").is_dir():
        from .transfer.report import build as build_transfer

        transfer = build_transfer(root)
    if (root / "reading").is_dir():
        from .audit.report import build as build_audit
        from .qualities import build as build_qualities

        if build_qualities(root, transfer=transfer):
            link += '<a class="button" href="qualities.html">Policy tests ↗</a>'
            if build_audit(root):
                link += '<a class="button" href="answerability-audit/explorer.html">Answerability audit ↗</a>'
    if transfer:
        link += '<a class="button" href="transfer.html">Transfer lab ↗</a>'
    if (root / "followup").is_dir():
        from .evidence.report import build as build_evidence
        from .followup.report import build as build_restoration

        if build_restoration(root):
            link += (
                '<a class="button" href="restoration.html">Selective restoration ↗</a>'
            )
        if build_evidence(root):
            link += '<a class="button" href="evidence.html">Evidence world ↗</a>'
    if (root / "speaker").is_dir():
        from .speaker.report import build as build_speaker

        link += build_speaker(root)
    if (root / "campaign").is_dir():
        from .campaign.report import build as build_campaign

        link += build_campaign(root)
    template = template.replace("<!--MECHANICS-->", link)
    for name in (
        "report.css",
        "statistics.js",
        "explorer.js",
        "charts.js",
        "judges.js",
    ):
        template = template.replace(f"/*{name}*/", (assets / name).read_text())
    content = json.dumps(data, allow_nan=False, separators=(",", ":"))
    output = template.replace("/*DATA*/", content.replace("<", "\\u003c"))
    (root / "index.html").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    report(parser.parse_args().run)
