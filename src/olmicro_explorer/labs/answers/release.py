"""Validate answer lab evidence with only the standard library."""

import gzip
import json
import math
from pathlib import Path


def require(ok, label):
    if not ok:
        raise ValueError(f"Invalid Answer lab data at {label}")


def check_table(t, keys):
    require(set(t["out"]) == keys == set(t["stats"]), "intervention matrix")
    base = t["out"]["base"]
    for key, rows in t["out"].items():
        require(
            len(rows) == 128
            and all(len(row) == 4 and all(0 <= z <= 1 for z in row) for row in rows),
            key,
        )
        for j in range(4):
            diff = sum(x[j] - y[j] for x, y in zip(rows, base, strict=True)) / 128
            stat = t["stats"][key][j]
            require(
                stat[0] == 64 and abs(stat[1] - diff) < 2e-7, key + " paired estimate"
            )
    for key, measures in t["net"].items():
        left, right = key.split("-")
        for j, estimate in enumerate(measures):
            diff = t["stats"][left][j][1] - t["stats"][right][j][1]
            require(abs(estimate[1] - diff) < 2e-7, key)


def verify(d):
    require(d["schema"] == 1 and d["complete"], "completion")
    require(len(d["pairs"]) == len({r["id"] for r in d["pairs"]}) == 192, "pairs")
    seeds = (2718, 3141)
    original = ("original", "mention", "key")
    if d["publicOnly"]:
        captures = {"small-2718/base"}
    else:
        require(d["arms"] == [*original, "direct", "staged"], "arms")
        captures = {f"small-{s}/{a}" for s in seeds for a in ("sft", *original)}
        captures.add("small-2718/base")
        require(
            set(d["pretraining"]) == {"small-2718/sft", "small-3141/sft"},
            "base controls",
        )
        captures.update(f"big-{s}/{a}" for s in seeds for a in ("sft", "dpo_ai"))
        require(len(d["tasks"]) == 480 and len(d["training"]) == 96, "panel")
        marks = d["marks"]
        require(marks == [0, 2, 4, 8, 16, 24, 32, 40, 48], "steps")
        for s in seeds:
            for label in ("human", "ai"):
                a = d["judge"][f"{s}-{label}"]
                require(
                    len(a) == 384
                    and all(
                        len(x) == 2
                        and all(len(y) == 4 and all(map(math.isfinite, y)) for y in x)
                        for x in a
                    ),
                    "reward scores",
                )
            g = d["results"][str(s)]
            for draw in [101, 307]:
                for arm in d["arms"]:
                    key = f"{draw}-{arm}"
                    h = g["runs"][key]
                    require([v["step"] for v in h] == list(range(2, 49, 2)), key)
                    require(
                        sorted(i for x in h for i in x["pids"]) == list(range(96)),
                        key + " prompts",
                    )
                    for row in h:
                        require(
                            all(
                                len(row[k]) == 16
                                for k in (
                                    "tagged",
                                    "scores",
                                    "additions",
                                    "advantage",
                                    "lengths",
                                )
                            ),
                            key + " rollouts",
                        )
                        require(
                            all(b in (0, 2) for b in row["additions"]), key + " bonus"
                        )
                    for step in marks[1:]:
                        replies = g["replies"][f"{key}-{step}"]
                        require(
                            len(replies) == (480 if step == 48 else 64),
                            key + " generation",
                        )
            for arm in ("sft", "grpo_human"):
                require(len(g["replies"][arm]) == 480, arm)
            for rows in g["replies"].values():
                require(
                    all(
                        tag in range(4)
                        and (not hit or tag == 1)
                        and n <= 40
                        and (eos or n == 40)
                        for _, tag, hit, n, eos in rows
                    ),
                    "generation labels",
                )
        for arm in d["arms"]:
            rows = [
                g["replies"][f"{draw}-{arm}-48"]
                for g in d["results"].values()
                for draw in (101, 307)
            ]
            mean = sum(
                a[1] == b[1] == 1
                for r in rows
                for a, b in zip(r[:128:2], r[1:128:2], strict=True)
            ) / (len(rows) * 64)
            require(
                abs(mean - d["comparisons"]["neutral"][arm][0][5][1]) < 1e-7,
                "paired requests",
            )
    require(d["captures"].keys() == captures, "policy coverage")
    for key, cell in d["captures"].items():
        big = key.startswith("big")
        expected = {"5", "10", "15", "20", "25", "30"} if big else {"5", "10"}
        require(set(cell["depth"]) == expected, "depth")
        for table in cell["depth"].values():
            check_table(table, {"base", "same", "opposite", "unrelated"})
        if key.endswith(("/sft", "/base")):
            require(len(d["terminal"]) == 64, "terminal words")
            keys = {
                "base",
                *(
                    f"{k}_{v}"
                    for k in ("top", "all", "bottom", "rest")
                    for v in ("same", "opposite", "unrelated", "moved", "sham")
                ),
                *(f"{k}{i}" for k in ("drop", "single") for i in range(3)),
            }
            check_table(cell["terminal"], keys)
        h = cell["heads"]
        require(
            sorted(h["order"]) == list(range(len(h["dev"]))) and len(h["prior"]) == 3,
            "heads",
        )
        for family in ("cards", "shelves", "phrases"):
            for fmt in ("word", "menu"):
                t = cell["tables"][f"{family}-{fmt}"]
                tests = {
                    "base",
                    "control",
                    "complement",
                    "allHeads",
                    "full",
                    "otherState",
                    "oppositeState",
                    "noise_scaled",
                }
                tests.update(
                    f"{n}_{k}"
                    for n in ("selected", "prior")
                    for k in ("same", "opposite", "unrelated")
                )
                if fmt == "menu":
                    tests.update(("selected_flip", "prior_flip"))
                tests.update(
                    f"{n}_{k}"
                    for n in ("word", "menu")
                    for k in (
                        "local",
                        "fixed",
                        "dense",
                        "allCodes",
                        "local_restart",
                        "local_scaled",
                        "dense_scaled",
                    )
                )
                check_table(t, tests)
                require(
                    len(t["codes"]) == 4
                    and all(
                        len(c["feature"]) == len(c["magnitude"]) == 128
                        for c in t["codes"].values()
                    ),
                    "dictionary fits",
                )
                sizes = [t["stats"][k][4] for k in tests if k.endswith("_scaled")]
                require(max(sizes) - min(sizes) < 2e-5, "matched edit sizes")
    return d


def load(path):
    return verify(json.loads(gzip.decompress(Path(path).read_bytes())))
