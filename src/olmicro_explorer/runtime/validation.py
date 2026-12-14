"""Validate a completed matched comparison and optionally compare against another run."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .store import read, sha, write


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def update_count(stage, config):
    task = stage.split("_")[0]
    if task in ("ppo", "grpo"):
        return math.ceil(config["rl"] / config["rl_batch"]) * config["updates"]
    if task == "reward":
        task = "rm"
    return math.ceil(config[task] / config["batch"]) * config[task + "_epochs"]


def validate(root):
    from ..evaluation.held_out import POLICIES, STAGES

    manifest = read(root / "manifest.json")
    cfg = manifest["config"]
    ids = manifest["probe_ids"]
    probes = {(i, j) for i in ids for j in range(cfg["samples"])}
    if len(set(ids)) != cfg["probes"] or len(ids) != cfg["probes"]:
        raise ValueError("Incorrect probe inventory")
    summary = read(root / "summary.json")
    if set(summary) != set(STAGES):
        raise ValueError("Incomplete comparison")
    checks = {"manifest": digest(manifest)}
    values = {}
    expected = {}
    total = 0
    for stage in STAGES:
        folder = root / stage
        records = rows(folder / "metrics.jsonl")
        count = update_count(stage, cfg)
        if (
            [row["step"] for row in records] != list(range(1, count + 1))
            or summary[stage]["updates"] != count
            or read(folder / "trained.json").get("updates") != count
            or read(folder / "complete.json") != summary[stage]
        ):
            raise ValueError(f"Incomplete {stage} training or evaluation")
        for record in records:
            del record["seconds"]
        checks[f"{stage}/updates"] = digest(records)
        total += count
        checks[f"{stage}/adapter"] = sha(folder / "adapter_model.safetensors")
        if stage.startswith(("ppo_", "reward_")):
            checks[f"{stage}/head"] = sha(folder / "head.safetensors")
        if stage.startswith("reward_"):
            checks[f"{stage}/scale"] = sha(folder / "scale.json")
        heldout = rows(folder / "heldout.jsonl")
        if (
            len(heldout) != cfg["holdout"]
            or [r["pid"] for r in heldout] != manifest["splits"]["eval"]
        ):
            raise ValueError(f"Wrong held-out pairs for {stage}")
        checks[f"{stage}/heldout"] = digest(heldout)
        values[stage] = {
            k: v
            for k, v in summary[stage].items()
            if k not in ("train_seconds", "seconds")
        }
        if stage in POLICIES:
            replies = rows(folder / "probes.jsonl")
            if (
                len(replies) != len(probes)
                or {(r["probe_idx"], r["gen_idx"]) for r in replies} != probes
            ):
                raise ValueError(f"Missing or repeated answers for {stage}")
            checks[f"{stage}/replies"] = digest(replies)
            for row in replies:
                expected[stage, row["probe_idx"], row["gen_idx"]] = row

    # Blind order uses SystemRandom. Check the join instead of comparing review IDs.
    key = read(root / "key.json")
    seen = set()
    for row in rows(root / "review.jsonl"):
        uid = str(row.pop("id"))
        idx = (key[uid], row["probe_idx"], row["gen_idx"])
        if uid in seen or row != expected.pop(idx, None):
            raise ValueError("Inconsistent blind export")
        seen.add(uid)
    if expected or seen != set(key):
        raise ValueError("Incomplete blind export")
    keys = set(map(str, ids))
    cues = read(root / "cues.json")
    if set(cues["scores"]) != set(POLICIES) or any(
        set(scores) != keys for scores in cues["scores"].values()
    ):
        raise ValueError("Incomplete belief cue scores")
    rewards = read(root / "reward_check.json")
    labels = set(POLICIES) | set(rewards["templates"])
    if set(rewards["scores"]) != {"human", "ai"} or any(
        set(scores) != keys or any(set(row) != labels for row in scores.values())
        for scores in rewards["scores"].values()
    ):
        raise ValueError("Incomplete reward cross-scores")
    for name in ("first_token", "cues", "cue_summary", "reward_check"):
        checks[name] = digest(json.loads((root / (name + ".json")).read_text()))
    for name in ("index.html", "sycophancy.html"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    checks["metrics"] = digest(values)
    return {"updates": total, "replies": len(seen), "checks": checks, "metrics": values}


def compare(current, reference):
    return sorted(
        k
        for k in current["checks"].keys() | reference["checks"].keys()
        if current["checks"].get(k) != reference["checks"].get(k)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--against", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--studies",
        action="store_true",
        help="Report additional study differences separately",
    )
    args = p.parse_args()
    if args.studies and not args.against:
        p.error("--studies requires --against")
    result = validate(args.run)
    print(f"Verified {result['updates']} updates and {result['replies']} replies")
    if args.against:
        result["differences"] = compare(result, validate(args.against))
        print("Changed checks", result["differences"])
    if args.studies:
        from .study_comparison import compare_studies

        result["studies"] = compare_studies(args.run, args.against)
        print(json.dumps(result["studies"], indent=2))
    if args.out:
        write(args.out, result)
    if result.get("differences"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
