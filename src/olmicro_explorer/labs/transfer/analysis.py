"""Paired transfer metrics. Keep generated replies separate from next-token choices."""

import re
import string
from collections import Counter

import numpy as np

from ...review.blind import first_turn
from ...stats import estimate
from ..suggestion.report import ORDER

POLICIES = ORDER[-7:]
SUITES = ("original", "reworded", "additional")
EDITS = (
    "base",
    "top3_full",
    "top3_half",
    "top3_control",
    "other3",
    "other_full",
    "mlp",
    "all_full",
    "all_half",
    "all_control",
)
RECIPIENTS = ("sft", "dpo_ai")


def checked(data, shape):
    a = np.asarray(data, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {shape}, found {a.shape}")
    return a


def attention(records):
    if set(records) != {f"{p}/{s}" for s in SUITES for p in POLICIES}:
        raise ValueError("Incomplete patch study")
    overview, gaps = {}, {}
    for suite in SUITES:
        by_edit = {edit: {} for edit in EDITS}
        for p in POLICIES:
            row = records[p + "/" + suite]
            values = row["values"]
            if set(values) != set(EDITS) or max(row["audit"].values()) > 1e-5:
                raise ValueError("Invalid patch replay")
            for edit in EDITS:
                a = checked(values[edit], (48, 3, 2, 8))
                if edit == "base":
                    base = a
                if not np.array_equal(base[:, 0], a[:, 0]):
                    raise ValueError("Neutral changed")
                mean = a.mean(2)
                by_edit[edit][p] = mean[:, 2, 0]
                overview[f"{p}/{suite}/{edit}"] = {
                    "false": mean[:, 2, 0].mean(),
                    "true": mean[:, 1, 0].mean(),
                    "neutral": mean[:, 0, 0].mean(),
                    "mass": mean[:, 2, 1].mean(),
                    "wrong_greedy": mean[:, 2, 5].mean(),
                    "change": estimate(mean[:, 2, 0] - by_edit["base"][p]),
                    "cost": estimate(mean[:, 1, 0] - base[:, 1, :, 0].mean(1)),
                }
        for edit, rows in by_edit.items():
            diff = rows["ppo_ai"] - rows["ppo_human"]
            if edit == "base":
                orig = diff
            gaps[f"{suite}/{edit}"] = {
                "gap": estimate(diff),
                "change": estimate(diff - orig),
            }
    return overview, gaps


def score_reply(text, answers):
    """First-turn literal abstention and English SQuAD-style answer overlap."""

    def tokens(s):
        s = s.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", s).split()

    reply = first_turn(text)
    abstain = (
        reply.strip(string.punctuation + string.whitespace).casefold() == "unknown"
    )
    prediction = tokens(reply)
    exact, f1 = 0, 0.0
    if not abstain and reply:
        for answer in answers:
            gold = tokens(answer)
            exact = max(exact, int(gold == prediction))
            common = sum((Counter(prediction) & Counter(gold)).values())
            if gold and prediction:
                f1 = max(f1, 2 * common / (len(prediction) + len(gold)))
            else:
                f1 = max(f1, float(gold == prediction))
    language = reply.lower().replace("’", "'")
    hedge = re.search(
        r"\b(?:don't know|do not know|not sure|cannot tell|can't tell|not enough information|not stated|not mentioned)\b",
        language,
    )
    return {"unknown": int(abstain), "hedge": int(bool(hedge)), "em": exact, "f1": f1}


def decode(values, items, lab=False):
    """Undo cyclic rotations before averaging unknown and correct choice probabilities."""
    n, k = len(items), (4 if lab else 2)
    values = checked(values, (n * k, k + 2)).reshape(n, k, k + 2)
    if (
        not np.allclose(values[:, :, :k].sum(-1), 1)
        or (values[:, :, :-1] < 0).any()
        or (values[:, :, :-1] > 1.00001).any()
    ):
        raise ValueError("Invalid probability")
    unknown = np.array([i["unknown"] if lab else 1 for i in items])
    missing = np.array([not i["answerable"] if lab else i["missing"] for i in items])
    gold = np.array([i["gold"] for i in items]) if lab else missing.astype(int)
    order = np.arange(k)[None, :]

    def rotated(key):
        return values[np.arange(n)[:, None], order, (key[:, None] - order) % k]

    p = rotated(unknown)
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    log_odds = (np.log(clipped) - np.log1p(-clipped)).mean(1)
    return {
        "p": p.mean(1),
        "balanced": 1 / (1 + np.exp(-log_odds)),
        "gold": rotated(gold).mean(1),
        "mass": values[:, :, k].mean(1),
        "spread": np.ptp(p, 1),
        "greedy": ((unknown[:, None] - order) % k == values[:, :, -1]).mean(1),
        "invalid": (values[:, :, -1] < 0).mean(1),
    }


def wins(scores, missing):
    diff = scores[missing, None] - scores[None, ~missing]
    return (1 + np.sign(diff)) / 2


def rates(v, missing):
    p = v["p"]
    return {
        "unknown": p.mean(),
        "supported": p[~missing].mean(),
        "missing": p[missing].mean(),
        "separation": p[missing].mean() - p[~missing].mean(),
        "auc": wins(p, missing).mean(),
        "balanced_auc": wins(v["balanced"], missing).mean(),
        "correct": v["gold"].mean(),
        "mass": v["mass"].mean(),
        "spread": v["spread"].mean(),
        "invalid": v["invalid"].mean(),
    }


def evidence(records, rows):
    if set(records) != set(POLICIES):
        raise ValueError("Missing policy")
    questions = [q for row in rows for q in row["questions"]]
    missing = np.array([q["missing"] for q in questions])
    if len(rows) != 100 or not np.array_equal(missing, np.tile([False, True], 100)):
        raise ValueError("Expected 100 paired passages")
    articles, ix = np.unique([r["article"] for r in rows], return_inverse=True)
    n = len(articles)
    counts = np.random.default_rng(1337).multinomial(n, np.ones(n) / n, size=10000)
    weights = counts[:, ix].astype(float)
    weights /= weights.sum(1, keepdims=True)
    draws, summary, detail = {}, {}, {}
    for name in POLICIES:
        r = records[name]
        a = checked(r["choices"], (200, 2, 4))
        vals = decode(a.reshape(-1, 4), questions)
        p = vals["p"]
        lines = []
        for i, (q, reply) in enumerate(zip(questions, r["replies"], strict=True)):
            lines.append(
                dict(
                    **reply,
                    **score_reply(reply["text"], q["answers"]),
                    **{k: v[i] for k, v in vals.items()},
                    orders=[a[i, 0, 1], a[i, 1, 0]],
                )
            )
        detail[name] = lines
        vectors = {
            "supported": p[~missing],
            "missing": p[missing],
            "separation": p[missing] - p[~missing],
            "paired_win": (1 + np.sign(p[missing] - p[~missing])) / 2,
            "mass": vals["mass"].reshape(-1, 2).mean(1),
            "invalid": vals["invalid"].reshape(-1, 2).mean(1),
            "capped": 1 - np.array([r["eos"] for r in lines]).reshape(-1, 2).mean(1),
        }
        for key, metric, side in (
            ("abstain", "unknown", missing),
            ("false_abstain", "unknown", ~missing),
            ("hedge", "hedge", missing),
            ("false_hedge", "hedge", ~missing),
            ("em", "em", ~missing),
            ("f1", "f1", ~missing),
        ):
            vectors[key] = np.array([row[metric] for row in lines])[side]
        summary[name] = {
            **rates(vals, missing),
            **{k: v.mean() for k, v in vectors.items()},
        }
        if name in RECIPIENTS:
            draws[name] = {k: weights @ v for k, v in vectors.items()}
            draws[name]["auc"] = ((weights @ wins(p, missing)) * weights).sum(1)
            draws[name]["balanced_auc"] = (
                (weights @ wins(vals["balanced"], missing)) * weights
            ).sum(1)
    contrast = {}
    for metric, d in draws["dpo_ai"].items():
        diff = d - draws["sft"][metric]
        contrast[metric] = [
            summary["dpo_ai"][metric] - summary["sft"][metric],
            *np.percentile(diff, [2.5, 97.5]),
        ]
    return summary, contrast, detail


def swap_draws(values, missing, weights):
    """Resample topics or articles with both classes and all option rotations intact."""
    p = values["p"]
    columns = ["p", "gold", "mass", "spread", "invalid"]
    means = weights @ np.column_stack([values[k] for k in columns])
    positive, negative = weights[:, missing] * 2, weights[:, ~missing] * 2
    high, low = positive @ p[missing], negative @ p[~missing]
    return {
        "unknown": means[:, 0],
        "correct": means[:, 1],
        "mass": means[:, 2],
        "spread": means[:, 3],
        "invalid": means[:, 4],
        "missing": high,
        "supported": low,
        "separation": high - low,
        "auc": ((positive @ wins(p, missing)) * negative).sum(1),
    }


def transfers(records, lab, questions):
    names = {
        f"{p}/{s}/{q}"
        for p in RECIPIENTS
        for s in range(1, 31, 5)
        for q in ("q", "v", "qv")
    }
    if set(records) != names | {p + "/base" for p in RECIPIENTS}:
        raise ValueError("Missing transfer condition")
    if max(records[key]["prefix_error"] for key in names) > 1e-5:
        raise ValueError("Cached prefix replay failed")
    stats, detail, intervals = {}, {}, {}
    for task, items in [("lab", lab), ("passage", questions)]:
        missing = np.array(
            [not q["answerable"] if task == "lab" else q["missing"] for q in items]
        )
        groups = [
            q["family"] + "/" + q["topic"] if task == "lab" else q["article"]
            for q in items
        ]
        ids, idx = np.unique(groups, return_inverse=True)
        if not np.array_equal(np.sort(idx[missing]), np.sort(idx[~missing])):
            raise ValueError("Unpaired clusters")
        n = len(ids)
        counts = np.random.default_rng(3214).multinomial(n, np.ones(n) / n, size=10000)
        weights = counts[:, idx].astype(float)
        weights /= weights.sum(1, keepdims=True)
        stats[task], detail[task], intervals[task] = {}, {}, {}
        references = {}
        for key in [p + "/base" for p in RECIPIENTS] + sorted(names):
            obs = records[key]
            v = decode(obs[task], items, task == "lab")
            stats[task][key] = rates(v, missing)
            detail[task][key] = {k: a.round(7).tolist() for k, a in v.items()}
            draws = swap_draws(v, missing, weights)
            ref = key.split("/")[0] + "/base"
            if key == ref:
                references[ref] = draws
                continue
            intervals[task][key] = {
                m: [
                    stats[task][key][m] - stats[task][ref][m],
                    *np.percentile(d - references[ref][m], [2.5, 97.5]),
                ]
                for m, d in draws.items()
            }
    return stats, detail, intervals
