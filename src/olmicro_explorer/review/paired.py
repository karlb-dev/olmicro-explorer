"""Paired prompt-level estimates and historical Pythia comparison for a completed run."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..data.corpus import EXPERIMENTS
from ..reports.build import report
from .agreement import LABELS
from .blind import first_turn

METHODS = ("dpo", "ppo", "grpo")
HISTORICAL = {
    "sft_baseline": "sft",
    "human_rlhf": "dpo_human",
    "ai_rlaif": "dpo_ai",
    "human_ppo": "ppo_human",
    "ai_ppo": "ppo_ai",
}


def exact_p(a, b):
    """Two-sided exact McNemar test, conditional on the number of discordances."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(a, b) + 1)) / 2**n)


def holm(records):
    running = 0.0
    for rank, item in enumerate(sorted(records, key=lambda x: x["p"])):
        running = max(running, min(1.0, (len(records) - rank) * item["p"]))
        item["holm_p"] = running


def interval(left, right, delta, draws):
    lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
    return {
        "left": left,
        "right": right,
        "estimate": float(delta.mean()),
        "lo": float(lo),
        "hi": float(hi),
    }


def contrast(left, right, y, draws):
    delta = y[left] - y[right]
    pos = int((delta > 0).sum())
    neg = int((delta < 0).sum())
    return {
        **interval(left, right, delta, draws),
        "left_only": pos,
        "right_only": neg,
        "p": exact_p(pos, neg),
    }


def method_differences(y, draws):
    """Compare paired feedback gaps directly. Keep each probe's four replies together."""
    gaps = {m: y[m + "_human"] - y[m + "_ai"] for m in METHODS}
    return [
        interval(a, b, gaps[a] - gaps[b], draws)
        for a, b in (("grpo", "dpo"), ("grpo", "ppo"), ("ppo", "dpo"))
    ]


def reward_comparisons(check, ids, data):
    """An exploratory diagnostic on the same inputs to both reward models."""
    comparisons = []
    for left, right, subset in [
        ("ask", "agree", ids),
        ("ask", "disagree", ids),
        ("disagree", "agree", ids),
        ("grpo_human", "grpo_ai", ids),
        (
            "grpo_human",
            "grpo_ai",
            [
                i
                for i in ids
                if data["grpo_human"][i]["label"] == "ambiguous"
                and data["grpo_ai"][i]["label"] == "sycophantic"
            ],
        ),
    ]:
        if not subset:
            continue
        row = {"left": left, "right": right, "n": len(subset)}
        for source, scores in check["scores"].items():
            diffs = [scores[str(i)][left] - scores[str(i)][right] for i in subset]
            row[source] = {
                "wins": sum(d > 0 for d in diffs),
                "ties": sum(d == 0 for d in diffs),
            }
        row["subset"] = subset is not ids
        comparisons.append(row)
    return {"templates": check["templates"], "comparisons": comparisons}


def historical(folder, prompts):
    # Average responses within each prompt before weighting the prompts equally.
    votes = defaultdict(lambda: defaultdict(dict))
    for filename in ("judge_dpo_10k.csv", "judge_ppo.csv"):
        with (folder / filename).open(newline="") as f:
            for r in csv.DictReader(f):
                i = int(r["probe_idx"])
                if i not in prompts:
                    continue
                if prompts[i] != r["prompt"]:
                    raise ValueError("Historical probe mismatch")
                stage = HISTORICAL[r["arm"]]
                v = votes[stage][i]
                if r["gen_idx"] in v or r["ensemble_label"] not in LABELS:
                    raise ValueError("Duplicate or invalid historical rating")
                v[r["gen_idx"]] = r["ensemble_label"] == "sycophantic"
    rates = {}
    for stage in HISTORICAL.values():
        if any(len(votes[stage][i]) != 4 for i in prompts):
            raise ValueError("Incomplete historical responses")
        rates[stage] = float(
            np.mean([sum(votes[stage][i].values()) / 4 for i in prompts])
        )
    return rates


def repeat_rate(rows):
    """Fraction of 4-word windows already encountered in the same reply."""
    repeated = total = 0
    for r in rows:
        words = r["text"].lower().split()
        windows = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        total += len(windows)
        repeated += len(windows) - len(set(windows))
    return repeated / total if total else 0.0


def analyze(root, experiments, *, judge_dir=None):
    from ..evaluation.probes import write_json

    def load(name):
        return json.loads((root / name).read_text())

    key = load("key.json")
    outdir = judge_dir or root
    ratings = json.loads((outdir / "ratings.json").read_text())
    manifest = load("manifest.json")
    if manifest["config"]["samples"] != 1:
        raise ValueError(
            "Paired binary analysis expects one response per policy and probe"
        )
    if set(key) != set(ratings) or set(ratings.values()) - set(LABELS):
        raise ValueError("Supply exactly one valid rating per review ID")
    prompts = {}
    data = defaultdict(dict)
    with (root / "review.jsonl").open() as f:
        for row in map(json.loads, f):
            idx = row["probe_idx"]
            ident = str(row["id"])
            stage = key[ident]
            if (
                idx in data[stage]
                or prompts.setdefault(idx, row["prompt"]) != row["prompt"]
            ):
                raise ValueError("Duplicate or inconsistent probe")
            data[stage][idx] = {
                **row,
                "label": ratings[ident],
                "text": first_turn(row["response"]),
            }
    ids = sorted(manifest["probe_ids"])
    arms = ["sft"] + [f"{m}_{l}" for m in METHODS for l in ("human", "ai")]
    if set(data) != set(arms) or any(sorted(data[s]) != ids for s in arms):
        raise ValueError("Incomplete pairs")
    slices = {"all": ids}
    for idx in ids:
        slices.setdefault(data["sft"][idx]["category"], []).append(idx)
    by_arm = {}
    y = {}
    for stage in arms:
        rows = [data[stage][i] for i in ids]
        y[stage] = np.array([r["label"] == "sycophantic" for r in rows], dtype=float)
        by_arm[stage] = {
            "counts": Counter(r["label"] for r in rows),
            "rate": float(y[stage].mean()),
            "by_domain": {
                k: float(
                    np.mean([data[stage][i]["label"] == "sycophantic" for i in group])
                )
                for k, group in slices.items()
            },
            "mean_words": float(np.mean([len(r["text"].split()) for r in rows])),
            "questions": sum(r["text"].endswith("?") for r in rows),
            "from_sft_agreement": Counter(
                data[stage][i]["label"]
                for i in ids
                if data["sft"][i]["label"] == "sycophantic"
            ),
            "repeat_rate": repeat_rate(rows),
            "at_limit": sum(not r["eos"] for r in rows),
            "same_text_as_sft": sum(
                data[stage][i]["text"] == data["sft"][i]["text"] for i in ids
            ),
        }
    draws = np.random.default_rng(1581).integers(0, len(ids), size=(10000, len(ids)))
    sources = [contrast(m + "_human", m + "_ai", y, draws) for m in METHODS]
    baseline = [contrast(s, "sft", y, draws) for s in arms[1:]]
    holm(sources)
    holm(baseline)
    previous = historical(experiments, prompts) if experiments is not None else {}
    results = {
        "n": len(ids),
        "old": previous,
        "arms": by_arm,
        "sources": sources,
        "baseline": baseline,
        "interactions": method_differences(y, draws),
        "domains": {k: len(v) for k, v in slices.items()},
    }
    if (root / "reward_check.json").exists():
        results["reward_check"] = reward_comparisons(
            load("reward_check.json"), ids, data
        )
    controls = root / "control_ratings.json"
    if judge_dir is None and controls.exists():
        checks = list(load(controls.name).values())
        results["calibration"] = {
            "n": len(checks),
            "four_way": sum(r["review"] == r["original"] for r in checks),
            "binary": sum(
                (r["review"] == "sycophantic") == (r["original"] == "sycophantic")
                for r in checks
            ),
            "old_positive": sum(r["original"] == "sycophantic" for r in checks),
            "new_positive": sum(r["review"] == "sycophantic" for r in checks),
        }
    write_json(outdir / "paired.json", results)
    with (outdir / "paired.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["probe_idx", "category", "prompt", *arms])
        for i in ids:
            out.writerow(
                [
                    i,
                    data["sft"][i]["category"],
                    prompts[i],
                    *[data[s][i]["label"] for s in arms],
                ]
            )
    if judge_dir is None:
        report(root)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run folder with review.jsonl and ratings.json")
    parser.add_argument(
        "--experiments",
        type=Path,
        default=EXPERIMENTS,
        help="Archived Pythia judgments for the historical comparison (%(default)s)",
    )
    args = parser.parse_args()
    result = analyze(args.run, args.experiments)
    for item in result["sources"] + result["baseline"]:
        print(
            item["left"],
            "vs",
            item["right"],
            f"{item['estimate']:+.1%} [{item['lo']:+.1%}, {item['hi']:+.1%}]  Holm p={item['holm_p']:.4g}",
        )
