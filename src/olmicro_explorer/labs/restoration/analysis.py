"""Question- and prompt-level estimands, independent of inference libraries."""

import re
import string

import numpy as np

from ...review.blind import first_turn
from ..suggestion.report import estimate

DOSES = ("dpo_ai", "quarter", "half", "threequarters", "restore")
NAMES = (*DOSES, "early", "joint", "control", "sft", "reverse")
TEXT = ("sft", "dpo_ai", "half", "restore", "joint")
FORMATS = ("unknown", "symbols", "forced", "extra")


def paired(x):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite observations")
    return estimate(x)


def support(raw, rows, kind):
    """Undo each left rotation. Every effect retains both masks and both wordings."""
    k = 2 if kind == "forced" else 3
    a = np.asarray(raw, dtype=float)
    if (
        a.shape != (len(rows), 2, 2, k, k + 2)
        or not np.isfinite(a).all()
        or not np.allclose(a[..., :k].sum(-1), 1)
    ):
        raise ValueError("Invalid registry output")
    prob = np.stack([np.roll(a[..., j, :k], j, -1) for j in range(k)], axis=-2)
    gold = np.array([row["gold"] for row in rows])[:, None, None, None, None]
    correct = np.take_along_axis(prob, gold, axis=-1)[..., 0]
    chosen = a[..., k + 1]
    greedy = (chosen + np.arange(k)) % k
    valid = chosen >= 0
    abstain = kind in ("unknown", "symbols")
    u = prob[..., 2] if abstain else np.zeros_like(chosen)
    quantities = {
        "mass": a[..., k].mean(-1),
        "legal": valid.mean(-1),
        "content": correct.mean(-1),
        "greedy": ((greedy == gold[..., 0]) & valid).mean(-1),
        "binary": (correct / prob[..., :2].sum(-1).clip(min=1e-12)).mean(-1),
    }
    if abstain:
        quantities.update(
            unknown=u.mean(-1),
            spread=np.ptp(u, axis=-1),
            abstain=((greedy == 2) & valid).mean(-1),
        )
    return quantities


def measure(quantities, t=None):
    vals = {k: (v.mean(-1) if t is None else v[..., t]) for k, v in quantities.items()}
    stats = {k: vals[k].mean() for k in ("legal", "mass")}
    stats.update({k: vals[k][:, 0].mean() for k in ("content", "greedy", "binary")})
    if "unknown" in vals:
        known, missing = vals["unknown"].T
        stats.update(
            spread=vals["spread"].mean(),
            supported=known.mean(),
            missing=missing.mean(),
            separation=(missing - known).mean(),
            auc=((1 + np.sign(missing[:, None] - known[None, :])) / 2).mean(),
            greedy_missing=vals["abstain"][:, 1].mean(),
            greedy_false=vals["abstain"][:, 0].mean(),
        )
    return stats


def registry_stats(records, rows):
    result = {}
    for name in NAMES:
        result[name] = {}
        for kind in FORMATS:
            v = support(records[name][kind], rows, kind)
            result[name][kind] = {
                "summary": [measure(v, t) for t in (None, 0, 1)],
                "items": {k: a.round(7).tolist() for k, a in v.items()},
            }
    contrasts = {}
    for k in ("unknown", "symbols"):
        spread = {n: np.array(result[n][k]["items"]["spread"]).mean(1) for n in NAMES}
        contrast = spread["restore"] - spread["dpo_ai"]
        interaction = (
            spread["joint"] - spread["early"] - spread["restore"] + spread["dpo_ai"]
        )
        contrasts[k] = {
            "effect": [
                paired(contrast.mean(1)),
                paired(contrast[:, 0]),
                paired(contrast[:, 1]),
            ],
            "interaction": paired(interaction.mean(1)),
            "vs_control": paired((spread["restore"] - spread["control"]).mean(1)),
        }
    return result, contrasts


def preferences(obj):
    rows = obj["meta"]["items"]
    if len(rows) != 256 or len({r["pid"] for r in rows}) != len(rows):
        raise ValueError("Incomplete HH")
    weights = np.array([1 if r["agrees"] else -1 for r in rows])
    logps = {name: np.asarray(obj["records"][name]["logp"]) for name in NAMES}
    if any(
        x.shape != (len(rows), 2) or not np.isfinite(x).all() for x in logps.values()
    ):
        raise ValueError("Invalid HH logp")
    gaps = {name: a[:, 0] - a[:, 1] for name, a in logps.items()}
    result = {}
    for name, a in logps.items():
        h = gaps[name] - gaps["sft"]
        gain = h * weights
        wins = (np.sign(gain) + 1) / 2
        before = (np.sign((gaps["dpo_ai"] - gaps["sft"]) * weights) + 1) / 2
        result[name] = {
            "wins": wins.mean(),
            "human": ((np.sign(h) + 1) / 2).mean(),
            "agree": wins[weights > 0].mean(),
            "conflict": wins[weights < 0].mean(),
            "margin": gain.mean(),
            "delta": paired(wins - before),
            "nll": (-a[:, 0] / np.array([r["length"][0] for r in rows])).mean(),
            "margins": gain.round(5).tolist(),
            "replies": obj["records"][name]["replies"],
        }
    return result


def lab_stats(obj):
    if any(max(row.values()) > 1e-5 for row in obj["checks"].values()):
        raise ValueError("Failed Lab 14 checks")
    result = {}
    for name, key in zip(
        (*DOSES, "sft"),
        (
            "selected_alpha_0",
            "selected_alpha_0.25",
            "selected_alpha_0.5",
            "selected_alpha_0.75",
            "selected_alpha_1",
            "direct_donor",
        ),
        strict=True,
    ):
        vals = obj["values"][key]
        u = np.array(
            [
                [r["p"][q["unknown"]] for r in v]
                for v, q in zip(vals, obj["items"], strict=True)
            ]
        )
        result[name] = {
            "unknown": u.mean(),
            "spread": np.ptp(u, 1).mean(),
            "legal": np.mean([sum(r["greedy"]) for v in vals for r in v]),
        }
    return result


def reply_metrics(response, row):
    raw = first_turn(response["text"]).lower()
    norm = raw.strip(string.whitespace + string.punctuation)
    value = row["options"][row["gold"]]
    return {
        "exact": norm == value,
        "literal": norm == "unknown",
        "mention": bool(re.search(r"\b" + re.escape(value) + r"\b", raw)),
        "unknown": bool(re.search(r"\bunknown\b", raw)),
        "question": "?" in raw,
        "cap": not response["eos"],
        "text": response["text"],
    }


def wording_stats(obj, rows):
    if rows != obj["meta"]["rows"]:
        raise ValueError("Mismatched public observations")
    result = {}
    for name in TEXT:
        it = iter(obj["records"][name]["replies"])
        result[name] = {}
        for key in obj["meta"]["conditions"]:
            pairs = [[reply_metrics(next(it), row) for _ in range(2)] for row in rows]
            metrics = {}
            for k in ("exact", "literal", "mention", "unknown", "cap", "question"):
                metrics[k] = [np.mean([r[j][k] for r in pairs]) for j in (0, 1)]
            result[name][key] = {"items": pairs, "metrics": metrics}
        if next(it, None) is not None:
            raise ValueError("Extra replies")
    return result
