"""Paired case estimates and compact action replays for the trajectory and credit labs."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..runtime.store import read, sha
from ..transfer.jobs import load
from ..transfer.report import save_csv
from . import credit, evaluate, train
from . import decisions as d
from ..provenance import matches


def interval(x):
    x = np.asarray(x, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite case vector")
    rng = np.random.default_rng(304927)
    draws = np.concatenate(
        [x[rng.integers(len(x), size=(250, len(x)))].mean(1) for _ in range(40)]
    )
    return [float(x.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


@lru_cache(32768)
def outcome(i, cost, new, seq):
    return d.score(d.ew.EvidenceWorld(d.case(i, new), cost, 3), seq)


def enforce(i, cost, seq, p):
    """Change only an attempted fourth query. The replacement always terminates."""
    if len(seq) != 4 or seq[-1] not in d.KEYS[6:]:
        raise ValueError("Expected a fourth query")
    opts = p[:6]
    pick = opts.index(max(opts))
    suffix = d.KEYS[pick]
    result = outcome(i, cost, False, seq[:-1] + suffix)
    return [suffix, round(result[0], 5), result[5], opts.count(max(opts)) > 1]


def summarize(design, values, scenes):
    """All estimands use the same hidden draw across layouts for each record."""
    if len(design) != len(values):
        raise ValueError("Missing episodes")
    metrics = []
    traces = []
    for j, ((i, layout, cost, probe), (seq, mass, top, probs)) in enumerate(
        zip(design, values, strict=True)
    ):
        u, regret, first, n, waste, status, _ = outcome(i, cost, probe == "novel", seq)
        if j < 800 and scenes is not None:
            if probs and (len(probs) != len(seq) or len(probs[0]) != 12):
                raise ValueError("Incomplete steps")
            prefix = ""
            for k, key in enumerate(seq):
                ident = str(j) + "-" + prefix
                if ident not in scenes:
                    steps = d.replay(i, layout, cost, probe, seq)
                    for l, s in enumerate(steps):
                        scenes[str(j) + "-" + seq[:l]] = [
                            s["prompt"],
                            [round(x, 6) for x in s["q"]],
                        ]
                prefix += key
            traces.append(
                [
                    seq,
                    round(u, 5),
                    round(regret, 5),
                    [[round(p, 4) for p in ps[:11]] for ps in probs],
                    enforce(i, cost, seq, probs[-1])
                    if status == "invalid_action"
                    else None,
                ]
            )
        metrics.append(
            [
                u,
                regret,
                first,
                n,
                waste,
                status == "correct",
                status == "abstained",
                status == "invalid_action",
                first < 1e-8,
                mass,
                top >= 0,
                d.KEYS.index(seq[0]),
                status == "incorrect",
            ]
        )
    return np.array(metrics), traces


COLUMNS = (
    "utility",
    "regret",
    "first_gap",
    "queries",
    "waste",
    "correct",
    "abstain",
    "invalid",
    "optimal",
    "mass",
    "legal",
    "action",
    "wrong",
)


def avg(x):
    return {
        k: float(v) for k, v in zip(COLUMNS, x.mean(0), strict=True) if k != "action"
    }


def breakdown(x):
    groups = {}
    for layout in range(4):
        for price in range(2):
            vals = x[:, layout, price]
            m = avg(vals)
            m["consistent"] = float((vals[:, 11] == x[:, 0, price, 11]).mean())
            m["patterns"] = [avg(vals[k::5]) for k in range(5)]
            groups[str(layout * 2 + price)] = m
    return groups


def rules(design, kind):
    out = []
    for i, layout, cost, probe in design:
        env = d.ew.EvidenceWorld(d.case(i, probe == "novel"), cost, 3)
        seq = ""
        while not env.done:
            o = env.observation()
            act = d.world.policy(o, kind)
            seq += d.KEYS[d.world.menu(o).index(act)]
            env.step(act)
        out.append([seq, 0, -1, []])
    return out


def compare(x, y):
    return [
        interval(x[:, 2:, price, 0].mean(1) - y[:, 2:, price, 0].mean(1))
        for price in range(2)
    ]


def cohort(root, rl=False):
    base = root / "campaign"
    dest = base / ("credit.csv" if rl else "training.csv")
    plan = list(evaluate.plans())
    if rl:
        plan = [(f"multi-{seed}", 128, False) for seed in train.SEEDS] + [
            (f"{m}-{seed}", 64, False) for seed in train.SEEDS for m in credit.METHODS
        ]
    paths = {}
    for name, step, full in plan:
        if rl and not name.startswith("multi-"):
            path = base / "credit" / (name + ".json.gz")
        else:
            path = base / "decisions" / f"{name}-{step}.json.gz"
        if not path.is_file():
            return
        paths[name, step] = path
    summary = {"data": {}, "inputs": {}, "contrasts": {}}
    traces, scenes, curves, output = {}, {}, {}, []
    finals = {}
    for name, step, full in plan:
        path = paths[name, step]
        obj = load(path)
        meta = obj["meta"]
        key = name + "-" + str(step)
        summary["inputs"][key] = sha(path)
        design = list(d.design(full))
        folder = base / "trajectories" / name
        if rl and not name.startswith("multi-"):
            start = (
                base
                / "trajectories"
                / ("multi-" + name.split("-")[1])
                / "128/adapter_model.safetensors"
            )
            if (
                meta["start"] != sha(start)
                or obj["weight"]
                != sha(base / "credit" / name / "adapter_model.safetensors")
                or not matches(credit.__file__, meta["code"])
                or not matches(d.__file__, meta["task"])
                or len(obj["history"]) != credit.STEPS
                or name != f"{meta['method']}-{meta['seed']}"
            ):
                raise ValueError("Credit identity changed")
            curves[key] = obj["history"]
        else:
            source = folder / str(step) if step else root / "sft"
            if any(meta[k] != v for k, v in evaluate.identity(source, full).items()):
                raise ValueError("Unexpected decision source")
            if step:
                training = read(folder / "training.json")
                if (
                    training["weights"][str(step)] != meta["sha256"]
                    or not matches(train.__file__, training["meta"]["code"])
                    or training["meta"]["base"]
                    != sha(root / "sft/adapter_model.safetensors")
                    or len(training["history"]) != 256
                ):
                    raise ValueError("Mismatched training")
                curves[name] = training["history"]
            if meta["all_orders"]:
                design.extend(
                    (i, j, 0.1, "exhaustive") for i in range(100) for j in range(4, 28)
                )
        numbers, traces[key] = summarize(design, obj["values"], scenes)
        panel = numbers[:800].reshape(100, 4, 2, -1)
        entry = {"panel": breakdown(panel)}
        if full:
            main = numbers[:8000].reshape(1000, 4, 2, -1)
            extra = numbers[8000:8450].reshape(150, 3, -1)
            entry["final"] = breakdown(main)
            entry["extra"] = [
                avg(main[:150, 2, 0]),
                *[avg(extra[:, j]) for j in range(3)],
            ]
            finals[name] = main
            if meta["all_orders"]:
                vals = numbers[8450:].reshape(100, 24, -1)
                grid = vals[:, :, 0]
                entry["sweep"] = {
                    "utility": grid.round(4).tolist(),
                    "action": vals[:, :, 11].astype(int).tolist(),
                    "range": interval(np.ptp(grid, axis=1)),
                    "constant": float(np.mean(np.ptp(vals[:, :, 11], axis=1) == 0)),
                }
        if rl:
            finals[name] = panel
        summary["data"][key] = entry
    design = list(d.design(not rl))
    for name in ("highest", "oracle"):
        mat, traces[name] = summarize(design, rules(design, name), scenes)
        nums = mat[: 800 if rl else 8000].reshape(-1, 4, 2, len(COLUMNS))
        panel = breakdown(nums[:100])
        summary["data"][name] = {"panel": panel, "final": breakdown(nums)}
        finals[name] = nums
    arms = credit.METHODS if rl else train.ARMS
    reference = "multi" if rl else "sorted"
    summary["budget"] = {}
    capped = {}
    for arm in dict.fromkeys([reference, *arms]):
        step = 128 if rl and arm == reference else 64 if rl else 256
        group = []
        for seed in train.SEEDS:
            records = traces[f"{arm}-{seed}-{step}"]
            group.append(
                [
                    [u, fix[1] if fix else u, int(bool(fix)), int(bool(fix and fix[3]))]
                    for _, u, _, _, fix in records
                ]
            )
        panel = np.array(group).reshape(len(train.SEEDS), 100, 4, 2, 4)
        capped[arm] = panel[:, :, 2:, 0].mean((0, 2))
    for arm, panel in capped.items():
        summary["budget"][arm] = {
            "raw": panel[:, 0].mean(),
            "capped": panel[:, 1].mean(),
            "invalid": panel[:, 2].mean(),
            "ties": int(round(panel[:, 3].sum() * len(train.SEEDS) * 2)),
            "gain": interval(panel[:, 1] - panel[:, 0]),
            "vs_reference": interval(panel[:, 1] - capped[reference][:, 1]),
        }
    for arm in arms:
        pairs = [
            (finals[f"{arm}-{s}"], finals[f"{reference}-{s}"]) for s in train.SEEDS
        ]
        x, y = np.mean(pairs, axis=0)
        summary["contrasts"][arm] = {
            "seeds": [compare(a, b) for a, b in pairs],
            "pooled": compare(x, y),
            "sorted_change": interval(x[:, 0, 0, 0] - y[:, 0, 0, 0]),
            "gap": interval(x[:, 2:, 0, 0].mean(1) - x[:, 0, 0, 0]),
            "regret": interval(x[:, 2:, 0, 1].mean(1) - y[:, 2:, 0, 1].mean(1)),
        }
    if not rl:
        contrast = summary["contrasts"]["multi"]
        summary["gate"] = {
            "Each seed gains on random rows": all(
                s[0][0] > 0 for s in contrast["seeds"]
            ),
            "Mean order gap below 0.05": abs(contrast["gap"][0]) < 0.05,
            "Sorted loss at most 0.05": contrast["sorted_change"][0] >= -0.05,
        }
    comparisons = (
        [("expectation", "teacher"), ("group", "rloo"), ("expectation", "group")]
        if rl
        else [("multi", "fixed"), ("repair", "multi"), ("repair", "fixed")]
    )
    summary["paired"] = {}
    for left, right in comparisons:
        change = np.mean(
            [
                finals[f"{left}-{s}"][:, 2:, 0] - finals[f"{right}-{s}"][:, 2:, 0]
                for s in train.SEEDS
            ],
            axis=(0, 2),
        )
        summary["paired"][left + "/" + right] = {
            k: interval(change[:, COLUMNS.index(k)])
            for k in ("utility", "correct", "invalid", "abstain")
        }
    for key, entry in summary["data"].items():
        for subset in ("panel", "final"):
            if subset not in entry:
                continue
            for ix, stats in entry[subset].items():
                for label, m in zip(
                    ("all", *d.ew.MODES), [stats, *stats["patterns"]], strict=True
                ):
                    row = {
                        "checkpoint": key,
                        "sample": subset,
                        "order": d.ROWS[int(ix) // 2],
                        "cost": d.PRICES[int(ix) % 2],
                        "pattern": label,
                    }
                    row.update({k: m.get(k) for k in COLUMNS if k != "action"})
                    if key in ("oracle", "highest"):
                        row.update(mass=None, legal=None)
                    output.append(row)
    save_csv(dest, output)
    return {
        "summary": summary,
        "curves": curves,
        "scenes": scenes,
        "traces": traces,
        "ids": [d.case(i)["case_id"][:10] for i in range(100)],
        "modes": list(d.ew.MODES),
        "orders": d.ORDERS,
    }
