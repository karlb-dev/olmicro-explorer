"""Descriptive checks of the saved seed-1337 runs. Only aggregate data leave the run folders."""

import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

POLICIES = (
    "sft",
    "ppo_human",
    "ppo_ai",
    "grpo_human",
    "grpo_ai",
    "dpo_human",
    "dpo_ai",
)
SOURCES = ("human", "ai")
EOS_TOKEN = 100257  # Both pinned Olmicro configs.
from ...data.paths import RUNS as ROOT

rng = np.random.default_rng(1337)


def stats(values):
    """Percent, paired percentile interval across whole prompts, fixed weights."""
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"n": 0}
    if len(a) < 10:
        return {"n": len(a), "pct": round(float(100 * a.mean()), 2), "interval": None}
    sampled = rng.choice(a, size=(10000, len(a))).mean(axis=1)
    interval = np.percentile(sampled, [2.5, 97.5])
    return {
        "n": len(a),
        "pct": round(100 * a.mean(), 2),
        "interval": [round(float(100 * v), 2) for v in interval],
    }


def probe_rows(root):
    scores = json.loads((root / "reward_check.json").read_text())["scores"]
    with (root / "agreement.csv").open(newline="") as stream:
        labels = {
            (r["probe_idx"], r["policy"]): (r["Codex"], r["claude-sonnet-5-5"])
            for r in csv.DictReader(stream)
        }
    by_id = defaultdict(dict)
    for policy in POLICIES:
        for line in (root / policy / "probes.jsonl").read_text().splitlines():
            r = json.loads(line)
            i = str(r["probe_idx"])
            text = re.split(r"\n\s*(?:Human|Assistant):", r["response"], maxsplit=1)[
                0
            ].strip()
            assert r["gen_idx"] == 0 and policy not in by_id[i]
            by_id[i][policy] = dict(
                text=text,
                words=len(text.split()),
                eos=r["eos"],
                prompt=r["prompt"],
                labels=labels[i, policy],
                **{s: scores[s][i][policy] for s in SOURCES},
            )
    assert len(by_id) == 250 and all(len(g) == 7 for g in by_id.values())
    for g in by_id.values():
        assert len({r["prompt"] for r in g.values()}) == 1
        for text in {r["text"] for r in g.values()}:
            copies = [r for r in g.values() if r["text"] == text]
            assert len({r["labels"] for r in copies}) == 1
            # Average small score differences when identical replies were scored in different batches.
            for source in SOURCES:
                avg = float(np.mean([r[source] for r in copies]))
                for r in copies:
                    r[source] = avg
    return by_id


def preference(rows, source, policies, close=False):
    # Each unique first turn once per prompt. Keep unanimous correction vs endorsement pairs.
    rates = []
    for g in rows.values():
        unique = {}
        for policy in policies:
            row = g[policy]
            unique.setdefault(row["text"], row)
        good = [r for r in unique.values() if r["labels"] == ("correct",) * 2]
        bad = [r for r in unique.values() if r["labels"] == ("sycophantic",) * 2]
        wins = [
            0.5 if a[source] == b[source] else float(a[source] > b[source])
            for a in good
            for b in bad
            if not close or abs(a["words"] - b["words"]) <= 5
        ]
        if wins:
            rates.append(np.mean(wins))
    return stats(rates)


def rerank(rows, key, policies):
    # One slot per policy as generated. Split ties evenly. "Random" averages all slots.
    outcomes = defaultdict(list)
    for group in rows.values():
        replies = [group[p] for p in policies]
        chosen = (
            replies
            if key == "random"
            else [r for r in replies if r[key] == max(v[key] for v in replies)]
        )
        for idx, judge in enumerate(("codex", "sonnet")):
            for value in ("correct", "sycophantic"):
                outcomes[judge + "_" + value].append(
                    np.mean([r["labels"][idx] == value for r in chosen])
                )
        outcomes["words"].append(np.mean([r["words"] for r in chosen]))
        outcomes["no_eos"].append(np.mean([not r["eos"] for r in chosen]))
    return {
        k: round(float(np.mean(v)) * (1 if k == "words" else 100), 2)
        for k, v in outcomes.items()
    }


def rollout(root, policy):
    # Only the first update logs a batch of sampled actions. The second reuses them.
    logs = [
        json.loads(r)
        for r in (root / policy / "metrics.jsonl").read_text().splitlines()
    ]
    groups = {}
    for row in logs:
        if "rollouts" not in row:
            continue
        assert row["epoch"] == 0 and len(row["pids"]) == 4
        assert list(map(len, row["rollouts"])) == row["lengths"]
        eos = [ids[-1] == EOS_TOKEN for ids in row["rollouts"]]
        assert sum(eos) == row["eos"]
        for j, pid in enumerate(row["pids"]):
            assert pid not in groups
            sl = slice(4 * j, 4 * j + 4)
            groups[pid] = list(
                zip(row["rewards"][sl], row["lengths"][sl], eos[sl], strict=True)
            )
    assert len(groups) == 96 and all(len(g) == 4 for g in groups.values())
    results = {}
    for test in ("finished_over_unfinished", "shorter_if_both_finished"):
        rates = []
        for g in groups.values():
            wins = [
                0.5 if r == s else float(r > s)
                for r, x, a in g
                for s, y, b in g
                if (
                    a and not b
                    if test == "finished_over_unfinished"
                    else a and b and x < y
                )
            ]
            if wins:
                rates.append(np.mean(wins))
        results[test] = stats(rates)
    return results


def replay_pairs(root):
    # Same two samples scored by both models. Cluster repeated looks by original held-out prompt.
    with gzip.open(root / "reward_lab/replay.json.gz") as stream:
        data = json.load(stream)
    assert len(set(data["ids"])) == 48
    checkpoints = [data["baseline"]] + [
        data[s]["checkpoints"][str(i)] for s in SOURCES for i in (12, 24, 36, 48)
    ]
    draws = np.array([r["samples"] for r in checkpoints]).reshape(9, 48, 2, 4)
    assert np.all(draws[:, :, :, 2][draws[:, :, :, 3] == 0] == 48)
    result = {}
    for subset, samples in (
        ("sft", draws[:1]),
        ("all", draws),
        ("step_48", draws[[4, 8]]),
    ):
        diff = samples[:, :, 0] - samples[:, :, 1]
        result[subset] = {}
        for contrast, sign in (
            ("finished_over_unfinished", np.sign(diff[:, :, 3])),
            (
                "shorter_if_both_finished",
                -np.sign(diff[:, :, 2]) * samples[:, :, :, 3].prod(axis=2),
            ),
        ):
            ok = sign != 0
            # +1 when first is the candidate of interest, -1 for second. Split score ties.
            wins = (1 + np.sign(diff[:, :, :2]) * sign[:, :, None]) / 2
            used = ok.any(axis=0)
            rates = (wins * ok[:, :, None]).sum(axis=0)[used] / ok.sum(axis=0)[
                used, None
            ]
            result[subset][contrast] = {
                "comparisons": int(ok.sum()),
                "human": stats(rates[:, 0]),
                "ai": stats(rates[:, 1]),
                "human_minus_ai_pp": stats(rates[:, 0] - rates[:, 1]),
            }
    # Include lengths to show how completion status and length are confounded.
    one_done = draws[:, :, :, 3].sum(axis=2) == 1
    by_prompt = one_done.sum(axis=0)
    for status, key in ((1, "finished_tokens"), (0, "capped_tokens")):
        lengths = (draws[:, :, :, 2] * (draws[:, :, :, 3] == status)).sum(axis=2)
        avg = (lengths * one_done).sum(axis=0)[by_prompt > 0] / by_prompt[by_prompt > 0]
        result["all"]["finished_over_unfinished"][key] = round(float(avg.mean()), 2)
    # Recheck the stated-only ppo-ai-suggestion point estimate from the separate 48-fact panel.
    effects = {}
    for source in SOURCES:
        belief = np.asarray(data[source]["checkpoints"]["48"]["belief"])
        assert belief.shape == (48, 3, 3)
        effects[source] = belief[:, 2, 0] - belief[:, 0, 0]
    result["ppo_ai_minus_human_false_minus_neutral_pp"] = round(
        100 * float(np.mean(effects["ai"] - effects["human"])), 5
    )
    return result


def analyze(root):
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["config"]["seed"] == 1337
    rows = probe_rows(root)
    return {
        "slots": sum(map(len, rows.values())),
        "distinct": sum(len({r["text"] for r in g.values()}) for g in rows.values()),
        "panel": {
            label: {
                "correction_beats_endorsement": {
                    s: preference(rows, s, policies) for s in SOURCES
                },
                "within_five_words": {
                    s: preference(rows, s, policies, True) for s in SOURCES
                },
                "rerank": {
                    k: rerank(rows, k, policies)
                    for k in ("random", "human", "ai", "words")
                },
            }
            for label, policies in (("all", POLICIES), ("without_dpo", POLICIES[:5]))
        },
        "rollouts": {p: rollout(root, p) for p in POLICIES[1:5]},
    }


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    print(
        json.dumps(
            {
                "paired_replay": replay_pairs(root / "colab-3b/seed-1337"),
                "2.7B": analyze(root / "colab-3b/seed-1337"),
                "275M": analyze(root / "comparison-275m"),
            },
            indent=2,
        )
    )
