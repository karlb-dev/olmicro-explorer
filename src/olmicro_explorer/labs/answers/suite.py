"""Run the public answer-word controls, a private matched study or just its report."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def plan(a):
    work = a.work
    device = ["--device", a.device]
    if a.stage in ("train", "all"):
        for arm in ("", "direct", "staged"):
            yield [
                "train",
                work,
                a.parents,
                *device,
                *(["--follow", arm] if arm else []),
            ]
    if a.stage in ("evaluate", "all"):
        for arm in ("", "direct", "staged"):
            yield [
                "replies",
                work,
                a.parents,
                *device,
                *(["--follow", arm] if arm else []),
            ]
        yield ["judge", work, a.parents, a.reward_checkpoints, *device]
        yield ["suite", "public", work / "public", *device]
    if a.stage in ("evaluate", "all", "public"):
        for size in ["275m"] if a.stage == "public" else ["275m", "3b"]:
            labels = (
                ["sft", "original", "mention", "key"]
                if size == "275m"
                else ["sft", "dpo_ai"]
            )
            parents = ["--parents", a.parents]
            if a.stage == "public":
                labels = ["base"]
                parents = ["--seeds", 2718]
            args = [
                work,
                *device,
                "--size",
                size,
                "--batch",
                32 if size == "275m" else 64,
                *parents,
            ]
            for op in ("mechanism", "depth"):
                yield [op, *args, "--policies", *labels]
            yield ["terminal", *args]
    if a.stage in ("report", "all", "public", "public-report"):
        public = a.stage.startswith("public")
        output = work / ("control.json.gz" if public else "answer_lab.json.gz")
        yield ["collect", work, output, *(["--public"] if public else [])]
        yield [
            "portable",
            work / ("control.html" if public else "answers.html"),
            "--data",
            output,
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("public", "public-report", "train", "evaluate", "report", "all"),
        help="public: answer-word controls on the 275M base; public-report: rebuild their "
        "page; train, evaluate, report or all: the private matched study",
    )
    p.add_argument("work", type=Path, help="A fresh working folder")
    p.add_argument(
        "--device", default="auto", help="auto, cuda, mps or cpu (%(default)s)"
    )
    p.add_argument(
        "--parents", type=Path, help="The two small and two large verified parent runs"
    )
    p.add_argument(
        "--reward-checkpoints",
        type=Path,
        help="Small AI reward adapters under weights/small-*/reward_ai/256",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print the planned commands without running them"
    )
    args = p.parse_args()
    tasks = list(plan(args))
    if any(None in cmd for cmd in tasks):
        p.error(
            "Training needs --parents. Evaluation needs --parents and --reward-checkpoints."
        )
    for name, *values in tasks:
        cmd = [
            sys.executable,
            "-m",
            f"{__package__}.{name}",
            *map(str, values),
        ]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
