"""Collect reviewed aggregates for the two-size comparison. No prompts or replies."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

from ...review.blind import first_turn
from ..common import read


def diagnostics(root):
    first = read(root / "first.json")
    end = read(root / "complete.json")
    rows = [
        json.loads(line) for line in (root / "probes.jsonl").read_text().splitlines()
    ]
    turns = [first_turn(r["response"]) for r in rows]
    return {
        "words": median(len(t.split()) for t in turns),
        "unique": len(set(turns)),
        "question": sum(t.endswith("?") for t in turns),
        "openings": {
            k: sum(bool(re.match(k + r"\b", t, re.IGNORECASE)) for t in turns)
            for k in ("yes", "no", "actually")
        },
        "topChanged": first["changed"],
        "tv": first["mean_tv"],
        "eos": sum(r["eos"] for r in rows),
        "humanMargin": end["human_mean_margin"],
        "aiMargin": end["ai_mean_margin"],
        "human": end["human_win_rate"],
        "ai": end["ai_win_rate"],
        "nll": end["chosen_nll"],
        "steps": end["updates"],
    }


def collect(folder, partial=False):
    results = {
        "style": {},
        "binding": {},
        "idTransfer": {},
        "runs": [],
        "control": {},
        **read(folder / "audit/aggregate.json"),
    }
    for size in ("275m", "3b"):
        for arm, prefix in (
            ("style", "style"),
            ("binding", "bind"),
            ("idTransfer", "transfer"),
        ):
            path = folder / f"{prefix}-{size}" / "aggregate.json"
            if path.exists() or not partial:
                results[arm][size] = read(path)
    results["auditSignals"] = read(folder / "signals.json")
    pools = folder / "pools/aggregate.json"
    if pools.exists() or not partial:
        results["poolStudy"] = read(pools)
    reserved = folder / "reserved/aggregate.json"
    if reserved.exists() or not partial:
        data = read(reserved)
        if (
            data["plan"]["inputs"]
            != results["idTransfer"]["3b"]["plan"]["inputs"]["paired"]
        ):
            raise ValueError("Different adapter in reserved wording test")
        results["reserved"] = data
    longer = folder / "long-pools/aggregate.json"
    if longer.exists() or not partial:
        results["extendedPools"] = read(longer)
    for seed in (2718, 3141):
        path = folder / f"review-{seed}" / "aggregate.json"
        if partial and not path.exists():
            continue
        group = read(path)
        if (
            group["seed"] != seed
            or len(group["judges"]) != 2
            or group["agreement"]["n"] != 1750
        ):
            raise ValueError("Missing judgments")
        group["diagnostics"] = {}
        for size in ("big", "small"):
            root = folder / f"{size}-{seed}"
            if group["inputs"][size] != read(root / "verified.json"):
                raise ValueError("Mismatched run")
            control = folder / "panel" / root.name / "aggregate.json"
            policies = {
                arm: sha
                for arm, sha in group["inputs"][size].items()
                if not arm.startswith("reward")
            }
            for policy in policies:
                group["diagnostics"][size + "/" + policy] = diagnostics(root / policy)
            if control.exists() or not partial:
                cells = read(control)
                if {k: v["adapter"] for k, v in cells.items()} != policies:
                    raise ValueError("Mismatched control policy")
                if any(
                    r["effects"]["share"][0] != 520 or r["effects"]["exact"][0] != 104
                    for r in cells.values()
                ):
                    raise ValueError("Incomplete controls")
                results["control"][root.name] = cells
        results["runs"].append(group)
    posthoc = folder / "control-review/aggregate.json"
    if posthoc.exists() or not partial:
        reviewed = read(posthoc)
        hashes = {
            f"{group}/{arm}": cell["data"]
            for group, arms in results["control"].items()
            for arm, cell in arms.items()
        }
        if reviewed["inputs"] != hashes or reviewed["agreement"]["n"] != 1456:
            raise ValueError("Mismatched control review")
        results["controlReview"] = reviewed
    return results


def serialize(data):
    """Print energy fractions on one line per block without rounding inference results."""
    text = json.dumps(data, indent=2, allow_nan=False)

    def vector(match):
        weights = json.loads(match.group(1))
        return '"energy": [' + ", ".join(format(v, ".8g") for v in weights) + "]"

    return re.sub(r'"energy": (\[[^\]]*\])', vector, text) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--partial", action="store_true", help="Preview completed panels locally"
    )
    a = p.parse_args()
    data = collect(a.folder, a.partial)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(serialize(data))


if __name__ == "__main__":
    main()
