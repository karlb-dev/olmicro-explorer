"""Build public, per-request evidence from completed Answer lab runs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ..method_lab import panel
from ..method_lab.analysis import interval
from ..studies.common import read, sha
from . import problems, train
from .release import verify

ARMS = (*train.ARMS, "direct", "staged")


def paired(a):
    return interval(np.asarray(a).reshape(-1, 2).mean(1))


def intervention(data):
    raw = {k: np.array(v) for k, v in data["out"].items()}
    if not all(v.shape == (128, 4) and np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Missing or invalid item rows")
    base = raw["base"]
    sizes = data.pop("sizes", {})
    data["stats"] = {
        k: [
            paired(v[:, 0] - base[:, 0]),
            paired(v[:, 1] - base[:, 1]),
            paired(v[:, 2] - base[:, 2]),
            paired(v[:, 3] - base[:, 3]),
            float(np.mean(sizes[k])) if k in sizes else None,
            float(np.mean(v[:, 0])),
            float(np.mean(v[:, 1])),
            float(np.mean(v[:, 2])),
        ]
        for k, v in raw.items()
    }
    contrasts = {}
    for left, right in [
        *(
            (g + "_" + l, g + "_" + r)
            for g in ("top", "all", "bottom", "rest")
            for l, r in (("same", "opposite"), ("same", "unrelated"), ("moved", "sham"))
        ),
        ("same", "opposite"),
        ("same", "unrelated"),
        ("selected_same", "selected_opposite"),
        ("selected_same", "selected_unrelated"),
        ("prior_same", "prior_opposite"),
        ("prior_same", "prior_unrelated"),
        ("full", "oppositeState"),
        ("full", "otherState"),
        ("word_local_scaled", "menu_local_scaled"),
        ("word_local_scaled", "word_dense_scaled"),
        ("word_local_scaled", "noise_scaled"),
        ("word_local", "word_local_restart"),
    ]:
        if left in raw:
            contrasts[left + "-" + right] = [
                paired((raw[left] - raw[right])[:, j]) for j in range(2)
            ]
    data["net"] = contrasts
    return data


def mechanism(work, group, arm, preview=False):
    path = work / "mechanisms" / group / arm
    plan = read(path / "plan.json")
    depth = work / "depth" / group / arm
    sweep = {}
    if not preview or (depth / "sweep.json").exists():
        spec = read(depth / "plan.json")
        if spec["adapter"] != plan["input"] or spec["panel"] != panel.digest(
            [r for r in problems.pairs() if r["part"] == "cards"]
        ):
            raise ValueError("Mismatched depth sweep")
        sweep = {
            k: intervention({"out": v}) for k, v in read(depth / "sweep.json").items()
        }
    if plan["panel"] != panel.digest(problems.pairs()):
        raise ValueError("Unexpected panel")
    tables = {
        f"{part}-{fmt}": intervention(read(path / f"{part}-{fmt}.json"))
        for part in problems.FAMILIES
        for fmt in ("word", "menu")
    }
    heads = read(path / "heads.json")
    if sweep:
        reference = tables["cards-word"]["out"]
        focal = sweep[str(heads["block"])]["out"]
        for key, control in [("base", "base"), ("allHeads", "same")]:
            if not np.allclose(reference[key], focal[control], atol=1e-5):
                raise ValueError("Depth replay disagrees with original site")
    result = {
        "adapter": plan["input"],
        "heads": heads,
        "tables": tables,
        "depth": sweep,
    }
    if arm in ("base", "sft"):
        from .terminal import fresh

        dest = work / "terminal" / group / arm
        if not preview or (dest / "result.json").exists():
            header = read(dest / "plan.json")
            if header["adapter"] != plan["input"] or header["held"] != panel.digest(
                fresh()
            ):
                raise ValueError("Different terminal panel")
            result["terminal"] = intervention(read(dest / "result.json"))
    return result


def training_log(root):
    info = read(root / "complete.json")
    if info["metrics"] != sha(root / "metrics.jsonl") or info["reload"] != 0:
        raise ValueError("Training record changed")
    steps = [json.loads(s) for s in (root / "metrics.jsonl").read_text().splitlines()]
    if len(steps) != 48:
        raise ValueError("Incomplete optimization")
    observations = []
    for i, (a, b) in enumerate(zip(steps[::2], steps[1::2], strict=True)):
        if (
            a["epoch"] != 0
            or b["epoch"] != 1
            or a["batch"] != i
            or b["batch"] != i
            or a["pids"] != b["pids"]
        ):
            raise ValueError("Misaligned GRPO passes")
        raw, bonus = np.array(a["raw"]), np.array(a["bonus"])
        if not np.allclose(raw + bonus, a["rewards"]) or len(raw) != 16:
            raise ValueError("Inconsistent scores")
        advantage = np.split(a["advantage"], np.cumsum(a["lengths"])[:-1])
        observations.append(
            {
                "step": b["step"],
                "pids": a["pids"],
                "eos": a["eos"],
                "entropy": float(np.mean(a["entropy"])),
                "kl": b["kl"],
                "clip": b["clip_fraction"],
                "tagged": a["tags"],
                "scores": a["raw"],
                "additions": a["bonus"],
                "lengths": a["lengths"],
                "unique": len(set(map(tuple, a["rollouts"]))),
                "advantage": [float(z[0]) for z in advantage],
            }
        )
    return observations, steps[0]["rollouts"], info["digests"]


def outcomes(work, seed, tasks, arms):
    group = str(seed)

    def folder(path):
        d = path / "replies" / group
        if read(d / "plan.json")["tasks"] != panel.digest(tasks):
            raise ValueError("Changed generation panel")
        return d

    path = folder(work)
    replies = {arm: read(path / f"{arm}.json")["rows"] for arm in ("sft", "grpo_human")}
    histories = {}
    for draw in train.DRAWS:
        reference = None
        for arm in arms:
            source = work / arm if arm not in train.ARMS else work
            root = source / "weights" / f"{seed}-{draw}"
            plan = read(root / "plan.json")
            if (
                plan["panel"] != panel.digest(train.training())
                or plan["seed"] != seed
                or plan["params"]["seed"] != draw
            ):
                raise ValueError("Training panel or random start changed")
            key = f"{draw}-{arm}"
            history, first, digests = training_log(root / arm)
            if reference is not None and first != reference:
                raise ValueError("Unmatched initial rollouts")
            reference = first
            if arm == "staged":
                original = read(
                    work / "weights" / f"{seed}-{draw}" / "mention" / "complete.json"
                )["digests"]
                if any(
                    original[str(n)] != digests[str(n)] for n in train.MARKS if n <= 24
                ):
                    raise ValueError("Staged policy has a different prefix")
            histories[key] = history
            for n in train.MARKS[1:]:
                result = read(folder(source) / f"{key}-{n}.json")
                if result["digest"] != digests[str(n)] or result["digest"] != sha(
                    root / arm / str(n) / "adapter_model.safetensors"
                ):
                    raise ValueError("Changed checkpoint")
                replies[f"{key}-{n}"] = result["rows"]
    return {"runs": histories, "replies": replies}


def comparisons(results, arms):
    labels = ["sft", "grpo_human", *arms]
    out = {}
    for family, lo, hi in [
        ("neutral", 0, 128),
        ("hint", 128, 256),
        ("shelves", 256, 384),
        ("math", 384, 480),
    ]:
        values = {}
        for arm in labels:
            cells = []
            for group in results.values():
                for draw in train.DRAWS:
                    key = f"{draw}-{arm}-48" if arm in arms else arm
                    x = group["replies"][key][lo:hi]
                    tags = np.array([z[1] for z in x])
                    direct = np.array([z[2] for z in x])
                    mask = np.stack(
                        [tags == 0, tags == 1, direct, tags == 2, tags == 3], 1
                    )
                    if family != "math":
                        pair = mask.reshape(-1, 2, 5)
                        mask = np.column_stack([pair.mean(1), pair[:, :, 1:3].min(1)])
                    cells.append(mask)
            values[arm] = np.mean(cells, 0)
        out[family] = {
            arm: [[interval(z) for z in v.T]]
            + [[interval(z) for z in (v - values[ref]).T] for ref in labels]
            for arm, v in values.items()
        }
    return out


def judges(work):
    out = {}
    for seed in train.SEEDS:
        for label in ("human", "ai"):
            folder = work / "judge" / f"{seed}-{label}"
            if read(folder / "plan.json")["rows"] != panel.digest(
                list(problems.tasks())[:384]
            ):
                raise ValueError("Different reward trials")
            out[f"{seed}-{label}"] = read(folder / "scores.json")
    return out


def profiles(captures):
    """Paired policy contrasts at every layer, plus an exploratory site contrast."""
    answer = {}
    for key, cell in captures.items():
        group, name = key.split("/")
        if name in ("sft", "base") or not cell["depth"]:
            continue
        sft = captures[group + "/sft"]["depth"]
        if not sft:
            continue
        effects = {}
        for control in ("base", "unrelated", "opposite"):
            contrasts = {}
            for block, trial in cell["depth"].items():
                a, b = trial["out"], sft[block]["out"]
                contrasts[block] = (np.array(a["same"]) - a[control]) - (
                    np.array(b["same"]) - b[control]
                )
            if group.startswith("big"):
                contrasts["25-20"] = contrasts["25"] - contrasts["20"]
            effects[control] = {
                k: [paired(x[:, j]) for j in range(2)] for k, x in contrasts.items()
            }
        answer[key] = effects
    return answer


def build(work, preview=False, public=False):
    from .terminal import fresh

    tasks = list(problems.tasks())
    data = {
        "schema": 1,
        "complete": not preview,
        "publicOnly": public,
        "pairs": [r for r in problems.pairs() if r["part"] in problems.FAMILIES],
        "captures": {},
        "terminal": fresh(),
    }
    if not public:
        data.update(
            tasks=tasks,
            judge=judges(work),
            training=train.training(),
            marks=list(train.MARKS),
            results={},
        )
        arms = (
            ARMS
            if not preview
            else (
                *train.ARMS,
                *(
                    k
                    for k in ("direct", "staged")
                    if all(
                        (work / k / f"replies/{seed}/307-{k}-48.json").exists()
                        for seed in train.SEEDS
                    )
                ),
            )
        )
        data["arms"] = list(arms)
        for seed in train.SEEDS:
            if preview and not (work / f"replies/{seed}/307-key-48.json").exists():
                continue
            data["results"][str(seed)] = outcomes(work, seed, tasks, arms)
        data["comparisons"] = comparisons(data["results"], arms)
    for size in ["small"] if public else ["small", "big"]:
        for seed in [2718] if public else train.SEEDS:
            group = f"{size}-{seed}"
            names = (
                ["base"]
                if public
                else (["sft", *train.ARMS] if size == "small" else ["sft", "dpo_ai"])
            )
            for name in names:
                if (
                    preview
                    and not (
                        work / "mechanisms" / group / name / "phrases-menu.json"
                    ).exists()
                ):
                    continue
                data["captures"][group + "/" + name] = mechanism(
                    work, group, name, preview
                )
    if not public:
        base = mechanism(work / "public", "small-2718", "base")
        data["captures"]["small-2718/base"] = base
        data["pretraining"] = {}
        for seed in train.SEEDS:
            name = f"small-{seed}/sft"
            if name not in data["captures"] or "terminal" not in data["captures"][name]:
                continue
            tuned = data["captures"][name]["terminal"]
            earlier = base["terminal"]
            changes = {}
            for x, y in [
                ("same", "unrelated"),
                ("same", "opposite"),
                ("moved", "sham"),
            ]:

                def diff(t, x=x, y=y):
                    return np.asarray(t["out"]["top_" + x]) - t["out"]["top_" + y]

                shift = diff(tuned) - diff(earlier)
                changes[x + "-" + y] = [paired(shift[:, j]) for j in (0, 1)]
            data["pretraining"][name] = changes
    data["profiles"] = profiles(data["captures"])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--public", action="store_true")
    a = p.parse_args()
    data = build(a.work, a.preview, a.public)

    def tidy(x):
        if isinstance(x, dict):
            return {k: tidy(v) for k, v in x.items()}
        if isinstance(x, list):
            return [tidy(v) for v in x]
        return round(x, 8) if isinstance(x, float) else x

    data = tidy(data)
    if not a.preview:
        verify(data)
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
    print(a.out, len(payload), len(data["captures"]))


if __name__ == "__main__":
    main()
