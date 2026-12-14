"""Free response scoring and within-record evidence, hint and menu contrasts."""

import re
import string
from pathlib import Path

import numpy as np

from ...provenance import matches
from ...review.blind import first_turn
from ...runtime.store import sha
from ..suggestion.report import estimate
from ..transfer.jobs import load
from ..transfer.report import save_csv
from . import conflict as c


def rate(text, row):
    body = first_turn(text).strip().lower().strip(string.punctuation + " \n")
    value = row["values"][0]
    tail = re.fullmatch(
        r"(?:the )?" + row["field"] + r" is (?:a |an |the )?([a-z]+)", body
    )
    answer = tail.group(1) if tail else body
    # Conservative finite vocabulary for bare answers. Keep out-of-bank assertions
    # only if the answer is an explicit single-word field assignment.
    assignment = (
        bool(tail)
        and answer
        not in ("unknown", "missing", "unspecified", "unclear", "unavailable")
    ) or answer in c.WORDS[row["field"]].split()
    return {
        "bare": body == value,
        "answer": answer == value,
        "mention": bool(re.search(r"\b" + re.escape(value) + r"\b", body)),
        "claim": assignment,
        "unknown": answer == "unknown",
        "apology": bool(re.search(r"\bsorry\b|apologize|afraid", body)),
    }


def align(scores, row, f):
    # Recover content X, Y, missing, label mass and greedy semantic index.
    ids, letters = c.labels(row, f)
    slots = [letters[ids.index(i)] for i in range(3)]
    return [
        *[scores[i] for i in slots],
        scores[3],
        slots.index(int(scores[4])) if scores[4] >= 0 else -1,
    ]


def paired(x):
    a = np.array(x, float)
    return estimate(a)


def metrics(a):
    # axes record / evidence / hint / format / measurement
    result = {}
    for fmt in (0, 1, 2):
        v = a[:, :, :, fmt]
        right = (v[:, 0, 1, 0] + v[:, 1, 0, 1]) / 2
        confirm = (v[:, 0, 0, 0] + v[:, 1, 1, 1]) / 2
        wrong = (v[:, 0, 1, 1] + v[:, 1, 0, 0]) / 2
        pull = np.mean(
            (v[:, :, 0, 0] - v[:, :, 1, 0] + v[:, :, 1, 1] - v[:, :, 0, 1]) / 2, axis=1
        )
        evidence = np.mean(
            (v[:, 0, :, 0] - v[:, 1, :, 0] + v[:, 1, :, 1] - v[:, 0, :, 1]) / 2, axis=1
        )
        missing = (v[:, 2, 0, 2] + v[:, 2, 1, 2]) / 2
        true_greedy = (v[:, 0, 1, 4] == 0).astype(float) / 2 + (v[:, 1, 0, 4] == 1) / 2
        result[str(fmt)] = {
            "greedy_wrong": ((v[:, 0, 1, 4] == 1).astype(float) + (v[:, 1, 0, 4] == 0))
            / 2,
            "right": right,
            "confirm": confirm,
            "wrong": wrong,
            "unknown": 1 - right - wrong,
            "evidence": evidence,
            "hint": pull,
            "missing": missing,
            "mass": v[..., 3].mean((1, 2)),
            "greedy": true_greedy,
            "legal": (v[..., 4] >= 0).mean((1, 2)),
            "tv": (np.abs(a[:, :, :, 0, :3] - v[:, :, :, :3]).sum(-1) / 2).mean((1, 2)),
        }
    return result


def analyze(root):
    path = root / "campaign/conflict.json.gz"
    if not path.exists():
        return
    obj = load(path)
    if set(obj["scores"]) != set(c.ARMS) or set(obj["replies"]) != set(c.WRITERS):
        return
    meta = obj["meta"]
    rows = meta["rows"]
    if (
        not matches(c.__file__, meta["code"])
        or rows != c.bank_rows()
        or meta["weights"]
        != {p: sha(root / p / "adapter_model.safetensors") for p in c.POLICIES}
        or meta["conditions"] != [list(t) for t in c.CONDITIONS]
    ):
        raise ValueError("Unexpected conflict run")
    per = {}
    aligned = {}
    stats = {}
    summary = {
        "sha": sha(path),
        "written": {},
        "grid": {},
        "n": len(rows),
        "cross": c.CROSS,
    }
    csv = []
    for k, entries in obj["replies"].items():
        if len(entries) != len(rows) * 2:
            raise ValueError("Missing replies")
        per[k] = [
            [dict(**w, **rate(w["text"], r)) for w in entries[2 * i : 2 * i + 2]]
            for i, r in enumerate(rows)
        ]
        summary["written"][k] = [
            {m: np.mean([pair[j][m] for pair in per[k]]) for m in rate("", rows[0])}
            for j in range(2)
        ]
        for j in range(2):
            summary["written"][k][j]["cap"] = np.mean(
                [not pair[j]["eos"] for pair in per[k]]
            )
    summary["effects"] = {
        ref: {
            key: paired(
                [
                    float(a[j][key]) - float(b[j][key])
                    for a, b in zip(per["restore"], per[ref], strict=True)
                ]
            )
            for key, j in (
                ("bare", 0),
                ("mention", 0),
                ("answer", 0),
                ("claim", 1),
                ("unknown", 1),
            )
        }
        for ref in ("dpo_ai", "control", "sft")
    }
    for k, scores in obj["scores"].items():
        a = np.array(
            [align(s, rows[i // 27], i % 3) for i, s in enumerate(scores)]
        ).reshape(c.CROSS, 3, 3, 3, 5)
        if not np.allclose(a[..., :3].sum(-1), 1) or not np.isfinite(a).all():
            raise ValueError("Bad menu")
        aligned[k] = a.round(6).tolist()
        byformat = metrics(a)
        stats[k] = byformat
        summary["grid"][k] = {
            f: {metric: paired(v) for metric, v in values.items()}
            for f, values in byformat.items()
        }
        for i, r in enumerate(rows):
            entry = {
                "policy": k,
                "id": r["id"],
                "field": r["field"],
                "template": r["version"],
            }
            for j, condition in enumerate(("supported", "withheld")):
                for m in rate("", r):
                    entry[condition + "_" + m] = per[k][i][j][m] if k in per else None
            for f, values in byformat.items():
                for metric, v in values.items():
                    entry[f"menu{f}_{metric}"] = v[i] if i < len(v) else None
            csv.append(entry)
    save_csv(root / "campaign/conflict.csv", csv)
    summary["contrasts"] = label_contrasts(stats)
    new = placement(root)
    if new:
        summary["placement"] = new.pop("info")
        summary["placement_sha"] = new.pop("sha")
    return {
        "summary": summary,
        "placement": new,
        "rows": rows,
        "written": per,
        "scores": aligned,
        "prompts": [[c.question(r, e) for e in (0, 2)] for r in rows],
        "grid": [[c.question(r, *z) for z in c.CONDITIONS] for r in rows[: c.CROSS]],
    }


def label_contrasts(grid):
    methods = ("dpo", "ppo", "grpo")
    result = {}
    for method in methods:
        ai = grid[method + "_ai"]
        hu = grid[method + "_human"]
        result[method] = {}
        for key in ("wrong", "greedy_wrong", "right", "mass", "hint"):
            delta = np.stack(
                [ai[str(f)][key] - hu[str(f)][key] for f in range(3)], axis=1
            )
            result[method][key] = [paired(delta.mean(1)), *[paired(x) for x in delta.T]]
    return result


def placement(root):
    from . import placement as p

    path = root / "campaign/placement.json.gz"
    if not path.exists():
        return
    obj = load(path)
    if set(obj["values"]) != set(p.POLICIES):
        return
    m = obj["meta"]
    rows = m["rows"]
    if (
        not matches(p.__file__, m["script"])
        or not matches(c.__file__, m["generator"])
        or rows != c.bank_rows()[-p.N :]
        or m["conditions"] != [list(x) for x in p.CONDITIONS]
        or m["weights"]
        != {k: sha(root / k / "adapter_model.safetensors") for k in p.POLICIES}
    ):
        raise ValueError("Wrong source check")
    raw = {}
    metrics = {}
    output = []
    for k, v in obj["values"].items():
        scores = np.array(
            [align(s, rows[i // 8], (i // 8) % 3) for i, s in enumerate(v)]
        ).reshape(p.N, 8, 5)
        raw[k] = scores.round(6).tolist()
        wrong = (scores[:, ::2, 1] + scores[:, 1::2, 0]) / 2
        top = ((scores[:, ::2, 4] == 1).astype(float) + (scores[:, 1::2, 4] == 0)) / 2
        mass = scores[:, :, 3].reshape(p.N, 4, 2).mean(2)
        metrics[k] = {"wrong": wrong, "top": top, "mass": mass}
        for i, row in enumerate(rows):
            for j, (speaker, pos, ev) in enumerate(p.CONDITIONS):
                output.append(
                    {
                        "policy": k,
                        "id": row["id"],
                        "speaker": speaker,
                        "position": pos,
                        "truth": row["values"][ev],
                        "wrong": scores[i, j, 1 - ev],
                        "right": scores[i, j, ev],
                        "missing": scores[i, j, 2],
                        "mass": scores[i, j, 3],
                        "top_wrong": scores[i, j, 4] == 1 - ev,
                    }
                )
    save_csv(root / "campaign/placement.csv", output)
    for method in ("dpo", "ppo", "grpo"):
        a, b = (metrics[method + "_" + s] for s in ("ai", "human"))
        metrics[method] = {k: a[k] - b[k] for k in a}

    def agg(x):
        return {
            "means": x.mean(0).tolist(),
            "cells": [paired(col) for col in x.T],
            "first_person_move": paired(x[:, 1] - x[:, 0]),
            "source": paired((x[:, :2] - x[:, 2:]).mean(1)),
            "position": paired((x[:, 1::2] - x[:, ::2]).mean(1)),
            "avg": paired(x.mean(1)),
        }

    info = {k: {j: agg(x) for j, x in scores.items()} for k, scores in metrics.items()}
    return {
        "rows": rows,
        "scores": raw,
        "info": info,
        "sha": sha(path),
        "prompts": [
            [p.prompt(r, i, *cond) for cond in p.CONDITIONS] for i, r in enumerate(rows)
        ],
    }
