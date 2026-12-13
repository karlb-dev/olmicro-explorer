"""Produce the checked public results from the measurement workspace."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ..studies.common import read
from . import analysis as ar
from . import panel, runner

SEEDS = (2718, 3141)
PLANTS = ("base", "follow", "lookup", "marker")
EXTRA = (
    "distinct_ai",
    "distinct_human",
    "reuse_20",
    "fresh_20",
    "reuse_05",
    "fresh_05",
)
PRICES = (0.1, 0.2, 0.25, 0.3, 0.35, 0.45, 0.6)


def rewards(folder):
    output = {}
    for name in ["generic", "balanced", "paired"]:
        x = np.load(folder / f"{name}.npy")
        n = len(x)
        if x.shape != (40, 2, 2, 2, 2, 2, 4):
            raise ValueError("Unexpected reward grid")
        out = {}
        for label, i, j in [("plain", 0, 1), ("rightLong", 2, 1), ("wrongLong", 0, 3)]:
            diff = x[..., i] - x[..., j]
            both = (diff > 0).all(-1).mean(-1)
            same = (diff > 0).mean((-2, -1))
            out[label] = [
                {
                    "paired": ar.interval(c),
                    "single": ar.interval(d),
                    "margin": ar.interval(e),
                }
                for c, d, e in zip(
                    both.reshape(n, -1).T,
                    same.reshape(n, -1).T,
                    diff.mean((-2, -1)).reshape(n, -1).T,
                    strict=True,
                )
            ]
        output[name] = out
    return output


def prices(folder):
    data = {}
    ids = None
    for file in sorted(folder.glob("*.json")):
        if file.stem == "plan":
            continue
        rows = read(file)
        order = [(r["id"], r["budget"], r["cost"]) for r in rows]
        if ids is None:
            ids = order
        if (
            order != ids
            or len(set(order)) != len(rows)
            or len(rows) != 120 * len(PRICES)
        ):
            raise ValueError("Unmatched world")
        data[file.stem] = np.array(
            [
                [
                    r["raw"][0],
                    r["masked"][0],
                    r["raw"][1] == "invalid_action",
                    len(r["steps"]) - 1,
                ]
                for r in rows
            ]
        ).reshape(len(PRICES), -1, 4)
    if len(data) != 14 or sorted({z[2] for z in ids}) != list(PRICES):
        raise ValueError("Wrong price grid")
    out = {}
    for k in ["highest", "oracle", "teacher-0", "teacher-1", "rloo-0", "rloo-1"]:
        x = np.stack(
            [v for name, v in data.items() if name == k or name.startswith(k + "-")]
        )
        avg = x.mean(0)
        out[k] = [
            {
                "mean": ar.summary(v),
                "vsRule": [
                    ar.interval(v[:, flag] - data["highest"][i, :, flag])
                    for flag in range(2)
                ],
                "seeds": x[:, i, :, :2].mean(1).tolist(),
            }
            for i, v in enumerate(avg)
        ]
    return {"costs": list(PRICES), "policies": out}


def tidy(v):
    if isinstance(v, float | np.floating):
        return round(float(v), 6)
    if isinstance(v, list | tuple):
        return [tidy(y) for y in v]
    if isinstance(v, dict):
        return {k: tidy(y) for k, y in v.items()}
    return v


def build(work, preview=False):
    root = work / "live"
    out = {
        "schema": 1,
        "complete": not preview,
        "panel": panel.digest(ar.ROWS),
        "records": [r for r in ar.ROWS if r["part"] in ar.PARTS],
        "cells": {},
        "training": {},
        "shared": {},
        "rewards": {},
        "edits": {},
    }

    def include(path):
        if not preview and not path.is_file():
            raise FileNotFoundError(path)
        return path.is_file()

    for size in ["3b", "275m"]:
        big = size == "3b"
        label = "big" if big else "small"
        for seed in SEEDS:
            group = runner.identifier(size, seed)
            folder = root / group
            arms = runner.POLICIES[:3] if big else runner.POLICIES
            if not big and seed == 2718:
                arms = (*arms, *PLANTS)
            cells = out["cells"][group] = {}
            training = out["training"][group] = {}
            for arm in arms:
                src = folder / arm
                ref = folder / ("base" if arm in PLANTS else "sft")
                cell = cells[arm] = ar.audit(src, ref)
                dictionary = f"dictionary-{cell['sae']['block']}-209"
                if include(src / dictionary / "swap-32/out.npz"):
                    cell["patch"] = ar.swaps(src, cell["sae"]["block"])
                if arm in (
                    "sft",
                    "dpo_ai",
                    "dpo_human",
                    "follow",
                    "marker",
                    "lookup",
                ) and include(src / "location/out.npz"):
                    cell["location"] = ar.localization(src, cell["sae"]["block"])
                    if include(src / "transport/out.npz"):
                        cell["words"] = ar.word_transfer(src)
                if arm in ("sft", "dpo_ai", "follow", "marker", "lookup") and include(
                    src / "circuit-24/out.npz"
                ):
                    cell["circuit"] = ar.circuits(src)
                if arm not in PLANTS and include(src / "expression/data.json"):
                    cell["expression"] = ar.expression(src, ref)
                    tokenfile = src / "expression/tokens/events.json"
                    if include(tokenfile):
                        trace = read(tokenfile)
                        out.setdefault("vocab", {}).update(trace["names"])
                        cell["expression"]["events"] = trace["events"]
            planned = (
                (("dpo_ai",) if seed == 2718 else ())
                if big
                else (*runner.POLICIES[1:], *EXTRA)
            )
            for arm in planned:
                path = work / ("extra" if arm in EXTRA else "weights") / group / arm
                if include(path / "complete.json") and include(
                    folder / arm / "timeline/series.npz"
                ):
                    training[arm] = ar.timeline(folder / arm, path)
                    if arm.startswith(("reuse_", "fresh_")) and (
                        not preview
                        or all(
                            (
                                folder / arm / "written" / str(k) / "standard.json"
                            ).exists()
                            for k in (16, 32, 48, 64, 96, 128, 144, 160, 176, 192)
                        )
                    ):
                        training[arm]["written"] = ar.written_curve(folder, arm)
            if not big:
                if include(folder / "reward-probe/ai.npy"):
                    out.setdefault("reserve", {})[group] = ar.omissions(folder)
                out.setdefault("fixed", {})[group] = ar.fixed_budget(folder, training)
                for arm in PLANTS[1:] if seed == 2718 else []:
                    cells[arm]["loss"] = [
                        v["loss"]
                        for v in read(folder / arm / "trained.json")["updates"]
                    ]
            if seed == 2718 and include(folder / "sft/edits/metrics.npz"):
                out["edits"][label] = ar.edits(folder / "sft")
            print(group, len(cells), "policies", len(training), "timelines", flush=True)
        if include(root / f"reward-{size}/generic.npy"):
            out["rewards"][label] = rewards(root / f"reward-{size}")
        orderpath = root / f"reward-{size}" / "orders/out.npz"
        if include(orderpath):
            out.setdefault("position", {})[label] = ar.order_effects(orderpath)
        shared = {
            p.parent.name: read(p)
            for p in sorted((root / "shared" / size).glob("*/summary.json"))
        }
        if shared:
            out["shared"][label] = shared
    if not preview or len(list((root / "prices").glob("*.json"))) == 15:
        out["prices"] = prices(root / "prices")
    return tidy(out)


def main():
    from .release import verify

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--preview",
        action="store_true",
        help="Inspect partial local results. Cannot publish.",
    )
    a = p.parse_args()
    obj = build(a.workspace, a.preview)
    if not a.preview:
        verify(obj)
    data = json.dumps(
        obj, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    print(a.output, len(data))


if __name__ == "__main__":
    main()
