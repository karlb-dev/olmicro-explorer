"""Replay the public controls or reproduce the measurement campaign in stages."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from . import runner
from .collect import PLANTS, SEEDS


def public_page(work):
    from ...explorer.portable import write
    from ..common import read
    from . import analysis as ar
    from .collect import tidy

    group = work / "live" / "small-2718"
    out = {}
    for arm in PLANTS:
        path = group / arm
        cell = ar.audit(path, group / "base")
        cell["patch"] = ar.swaps(path, 8)
        if arm != "base":
            cell["location"] = ar.localization(path, 8)
            cell["circuit"] = ar.circuits(path)
            cell["words"] = ar.word_transfer(path)
            cell["loss"] = [v["loss"] for v in read(path / "trained.json")["updates"]]
        out[arm] = cell
    data = {
        "controlsOnly": True,
        "cells": {group.name: out},
        "shared": {},
        "records": [r for r in ar.ROWS if r["part"] in ar.PARTS],
    }
    write(tidy(data), work / "controls.html")


def commands(a):
    live = a.work / "live"
    weights = a.work / "weights"
    extra = a.work / "extra"
    device = ["--device", a.device]
    if a.stage in ("train", "all"):
        for size, seed in [("275m", 2718), ("275m", 3141), ("3b", 2718)]:
            yield [
                "trajectory",
                a.parents,
                weights,
                "--size",
                size,
                "--seed",
                seed,
                *device,
            ]
        yield ["reuse", a.parents, a.expanded, extra, *device]
    if a.stage in ("public", "all"):
        yield ["capture", live, *device]
        yield ["planted", live, *device]
        yield ["public_features", live]
        yield ["readouts", live / "small-2718", *PLANTS, "--source", "base"]
        yield ["intervene", live, *device]
        for name in ["intervene", "circuits", "localize", "transport"]:
            yield [name, live, *device, "--plants", *PLANTS[1:]]
        yield ["suite", "public-report", a.work]
    if a.stage in ("evaluate", "all"):
        for size in ("275m", "3b"):
            small = size == "275m"
            policies = runner.POLICIES if small else runner.POLICIES[:3]
            solver = "cpu" if small or a.device != "cuda" else "cuda"
            for seed in SEEDS:
                group = runner.identifier(size, seed)
                inputs = [
                    live,
                    "--size",
                    size,
                    "--parents",
                    a.parents,
                    "--seed",
                    seed,
                    *device,
                ]
                opts = [
                    *inputs,
                    "--batch",
                    32 if small else 64,
                    "--trajectory",
                    weights,
                ]
                yield ["capture", *opts, "--policies", *policies]
                yield [
                    "features",
                    live,
                    "--size",
                    size,
                    "--seed",
                    seed,
                    "--device",
                    solver,
                    "--policies",
                    *policies,
                ]
                yield ["readouts", live / group, *policies]
                yield ["intervene", *opts, "--policies", *policies]
                yield ["circuits", *opts, "--policies", "sft", "dpo_ai"]
                for op in ("localize", "transport"):
                    yield [op, *opts, "--policies", *runner.POLICIES[:3]]
                yield [
                    "expression",
                    *inputs,
                    "--trajectory",
                    weights,
                    "--policies",
                    *policies,
                ]
                yield [
                    "tokens",
                    *inputs,
                    "--trajectory",
                    weights,
                    "--policies",
                    *policies,
                ]
                if small:
                    yield ["late", a.work, a.parents, "--seed", seed, *device]
                    for op in ("replication", "reward_probe"):
                        yield [op, *inputs, "--trajectory", weights]
                if seed == 2718:
                    yield ["edits", *inputs, "--policies", "sft"]
                if small or seed == 2718:
                    yield [
                        "progression",
                        *inputs,
                        "--batch",
                        64,
                        "--trajectory",
                        weights,
                    ]
                if small:
                    yield ["progression", *inputs, "--batch", 64, "--trajectory", extra]
            yield ["shared", live, "--size", size, "--device", solver]
    if a.stage in ("legacy", "all"):
        for size, root in (("275m", a.small), ("3b", a.large)):
            yield ["stress", "reward", root, a.parents, live, *device, "--size", size]
            yield ["order", root, a.parents, live, *device, "--size", size]
        yield ["stress", "prices", a.small, a.budget, live, *device, "--n", 120]
    if a.stage in ("report", "all"):
        bundle = a.work / "method_lab.json.gz"
        yield ["collect", a.work, bundle]
        yield ["portable", a.work / "methods.html", "--data", bundle]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "public",
            "public-report",
            "train",
            "evaluate",
            "legacy",
            "report",
            "all",
        ),
        help="public: controls on the 275M base; public-report: rebuild their page; "
        "train, evaluate, legacy, report or all: the private campaign",
    )
    p.add_argument("work", type=Path, help="A fresh working folder")
    inputs = {
        "parents": "Verified parent runs and splits from the replication study",
        "expanded": "Prepared fourfold HH split",
        "small": "Original 275M comparison run",
        "large": "Original 2.7B comparison run",
        "budget": "Rollout-budget adapter folder",
    }
    for k, text in inputs.items():
        p.add_argument("--" + k, type=Path, help=text)
    p.add_argument(
        "--device", default="auto", help="auto, cuda, mps or cpu (%(default)s)"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print the planned commands without running them"
    )
    a = p.parse_args()
    if a.stage == "public-report":
        if not a.dry_run:
            public_page(a.work)
        return
    plan = list(commands(a))
    if any(None in op for op in plan):
        p.error(
            "Train needs --parents and --expanded. Evaluate needs --parents. Legacy needs --parents, --small, --large and --budget."
        )
    for name, *args in plan:
        cmd = [sys.executable, "-m", f"{__package__}.{name}", *map(str, args)]
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)
    print("Planned" if a.dry_run else "Finished", len(plan), "stages")


if __name__ == "__main__":
    main()
