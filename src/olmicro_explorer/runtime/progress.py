"""Read the latest Colab log and show per-stage progress without touching the runtime."""

import argparse
import json
import math
import re
from pathlib import Path


def schedule(c):
    order = {"sft": math.ceil(c["sft"] / c["batch"]) * c["sft_epochs"]}
    for stage, count in (
        ("dpo", math.ceil(c["dpo"] / c["batch"]) * c["dpo_epochs"]),
        ("reward", math.ceil(c["rm"] / c["batch"]) * c["rm_epochs"]),
        ("ppo", math.ceil(c["rl"] / c["rl_batch"]) * c["updates"]),
        ("grpo", math.ceil(c["rl"] / c["rl_batch"]) * c["updates"]),
    ):
        for label in ("human", "ai"):
            order[stage + "_" + label] = count
    return order


def progress(lines, order):
    seen = dict.fromkeys(order, 0)
    phase = "Loading"
    current = None
    for line in lines:
        if line.startswith(("Training ", "Restored ")):
            stage = line.split()[1]
            if stage not in order:
                continue
            current = phase = stage
            if line.startswith("Restored "):
                seen[stage] = order[stage]
            for earlier in order:
                if earlier == stage:
                    break
                seen[earlier] = order[earlier]
        elif (m := re.match(r"\s+(\w+) step (\d+) ", line)) and m[1] in order:
            seen[m[1]] = int(m[2])
            current = phase = m[1]
        elif line.startswith("Scoring DPO"):
            seen["sft"] = order["sft"]
            phase = "Scoring DPO pairs"
            current = None
        elif line.startswith(
            (
                "Scored ",
                "Evaluating ",
                "human reward model",
                "ai reward model",
                "Finished ",
            )
        ):
            seen = dict(order)
            current = None
            phase = line
    return seen, current, phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        nargs="?",
        default=Path("alignment/runs/colab-3b"),
        help="Collector output folder (%(default)s)",
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="Training seed of the run (%(default)s)"
    )
    parser.add_argument(
        "--job", default="full", help="Remote log and exit marker stem (%(default)s)"
    )
    args = parser.parse_args()
    folder = args.folder
    run = folder / f"seed-{args.seed}"
    manifest = run / "manifest.json"
    if not manifest.exists():
        manifest = folder / "checkpoint" / run.name / "manifest.json"
    order = schedule(json.loads(manifest.read_text())["config"])
    lines = (folder / (args.job + ".log")).read_text().splitlines()
    seen, current, phase = progress(lines, order)
    print("Latest local log ·", phase)
    for stage, total in order.items():
        mark = "✓" if seen[stage] == total else "→" if stage == current else "·"
        print(f"  {mark} {stage:14} {seen[stage]:3}/{total}")
    print(
        sum(seen.values()),
        "of",
        sum(order.values()),
        "training updates confirmed · log interval 25 steps",
    )
    status = folder / (args.job + ".exit")
    if status.exists() and status.read_text().strip() != "0":
        print("Colab job failed. See", folder / (args.job + ".log"))
    if (run / "index.html").exists():
        print("Downloaded", run / "index.html")
    elif f"Finished {run.name}" in lines:
        print("Colab finished · waiting for verified downloads")
    if (run / "agreement.json").exists():
        print("Both reviews ready ·", run / "agreement.json")
    else:
        log = folder / "sonnet.log"
        if log.exists() and log.stat().st_size:
            print(log.read_text().splitlines()[-1])


if __name__ == "__main__":
    main()
