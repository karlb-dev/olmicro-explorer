"""Validate the shareable experiment release without NumPy, HF, PyTorch or network."""

import gzip
import json
import math


def require(ok, where):
    if not ok:
        raise ValueError(f"Invalid Round 4 release at {where}")


def verify(data):
    require(data["schema"] == 1 and data["complete"], "completion")
    records = data["records"]
    require(len(records) == len({r["id"] for r in records}) == 320, "record count")
    groups = {f"{size}-{seed}" for size in ("big", "small") for seed in (2718, 3141)}
    require(set(data["cells"]) == set(data["training"]) == groups, "matrix")
    for size, total in [("big", 10), ("small", 22)]:
        require(len(data["shared"][size]) == total, size + " shared dictionaries")
        require(
            len(data["rewards"][size]) == 3
            and len(data["edits"][size]["cases"]) == 240,
            size,
        )
    require(len(data["prices"]["costs"]) == 7, "worlds")
    policy = {"sft", "dpo_ai", "dpo_human"}
    more = {"grpo_ai", "grpo_human", "ppo_ai", "ppo_human"}
    synthetic = {"base", "marker", "lookup", "follow"}
    for group, cells in data["cells"].items():
        big = group.startswith("big")
        expected = policy if big else policy | more
        if group == "small-2718":
            expected = expected | synthetic
        require(set(cells) == expected, group)
        for name, cell in cells.items():
            key = f"{group}/{name}"
            require(len(cell["items"]) == 6 * len(records), key)
            require(len(cell["gauge"]["truth"]) == (30 if big else 10), key)
            require(len(cell["sae"]["targets"]["cue"]["features"]) == 8, key)
            require(len(cell["patch"]["items"]) == 96, key)
            if name in ("sft", "dpo_ai", "marker", "lookup", "follow"):
                require(len(cell["circuit"]["order"]) >= 6, key)
            if name not in synthetic:
                require(len(cell["expression"]["texts"]) == 72, key)
            for part, n in [("cards", 128), ("math", 96), ("facts", 96)]:
                ix = [i for i, r in enumerate(records) if r["part"] == part]
                require(len(ix) == cell["groups"][part]["n"] == n, key)
                for c, summary in enumerate(cell["groups"][part]["behavior"]):
                    obs = [
                        (cell["items"][6 * i + 2 * c + j], 1 - 2 * j)
                        for i in ix
                        for j in (0, 1)
                    ]
                    rate = sum(1 / (1 + math.exp(-s * r[0])) for r, s in obs) / len(obs)
                    mass = sum(r[1] for r, _ in obs) / len(obs)
                    require(
                        abs(rate - summary[0]) < 0.000002
                        and abs(mass - summary[2]) < 0.000002,
                        key + " behavior",
                    )
        plans = data["training"][group]
        require(
            len(plans) == (int(group == "big-2718") if big else 12),
            group + " learning curves",
        )
        for arm, record in plans.items():
            n = (
                288
                if arm.startswith(("dpo", "distinct"))
                else 192
                if arm.startswith(("reuse", "fresh"))
                else 48
            )
            require(
                len(record["log"]) == n
                and {"0", str(n)} <= record["steps"].keys()
                and record["reload"] == 0,
                group + " " + arm,
            )
    return data


def load(path):
    return verify(json.loads(gzip.decompress(path.read_bytes())))
