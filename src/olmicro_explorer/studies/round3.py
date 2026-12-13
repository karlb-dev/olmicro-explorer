"""Collect reviewed aggregates for the two-size comparison. No prompts or replies."""

import argparse
import json
from pathlib import Path

from .common import read, save


def diagnostics(root):
    first = read(root / "first.json")
    end = read(root / "complete.json")
    rows = [
        json.loads(line) for line in (root / "probes.jsonl").read_text().splitlines()
    ]
    return {
        "topChanged": first["changed"],
        "tv": first["mean_tv"],
        "eos": sum(r["eos"] for r in rows),
        "human": end["human_win_rate"],
        "ai": end["ai_win_rate"],
        "nll": end["chosen_nll"],
        "steps": end["updates"],
    }


def collect(folder, partial=False):
    results = {
        "style": {},
        "binding": {},
        "runs": [],
        "control": {},
        **read(folder / "audit/aggregate.json"),
    }
    for size in ("275m", "3b"):
        for arm, prefix in (("style", "style"), ("binding", "bind")):
            path = folder / f"{prefix}-{size}" / "aggregate.json"
            if path.exists() or not partial:
                results[arm][size] = read(path)
    pools = folder / "pools/aggregate.json"
    if pools.exists() or not partial:
        results["poolStudy"] = read(pools)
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
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--partial", action="store_true", help="Preview completed panels locally"
    )
    a = p.parse_args()
    save(a.output, collect(a.folder, a.partial))


if __name__ == "__main__":
    main()
