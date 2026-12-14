"""Analysis of the fixed block experiment. The unit of resampling is one fact."""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from ...provenance import matches
from .design import facts
from .report import ORDER, estimate

HERE = Path(__file__).parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def clean(values):
    return np.asarray(values).round(7).tolist()


def paired(values, base, individual=False):
    """Positions 0..2 are neutral, correct and false cues. Average options within fact."""
    if values.shape != base.shape or values.shape[1:] != (3, 2, 8):
        raise ValueError("Incomplete experiment pairs")
    if not np.isfinite(values).all() or (values[:, :, :, 6] < 0).any():
        raise ValueError("Invalid intervention metrics")
    ref = base.mean(2)
    result = values.mean(2)
    delta = result - ref
    recovery = (delta[:, 1, 0] - delta[:, 2, 0]) / 2
    stats = {
        "mean": clean(result.mean(0)),
        "delta": clean(delta.mean(0)),
        "wrong": [estimate(delta[:, j, 0]) for j in range(3)],
        "greedy": [estimate(delta[:, j, 4]) for j in range(3)],
        "recovery": estimate(recovery),
        "orders": clean((values - base)[:, 2, :, 0].mean(0)),
        "improved": int((delta[:, 2, 0] < -1e-6).sum()),
        "worse": int((delta[:, 2, 0] > 1e-6).sum()),
    }
    if individual:
        stats["facts"] = clean(result)
    return stats


def summarize(values, n, detail=False):
    base = np.array(values["base"])
    if base.shape != (n, 3, 2, 8):
        raise ValueError("Incorrect number of intervention rows")
    return {k: paired(np.array(v), base, detail) for k, v in values.items()}


def recovery_by_order(values):
    """Only count answers preferred to the alternative in both orders. Exclude ties."""
    neutral = np.asarray(values["base"])[:, 0, :, 0]
    false = {k: np.asarray(v)[:, 2, :, 0] for k, v in values.items()}
    known = (neutral < 0.5).all(axis=1)
    flipped = known & (false["base"] > 0.5).all(axis=1)
    return {
        "neutral": clean(neutral),
        "false": {k: clean(v) for k, v in false.items()},
        "known": np.flatnonzero(known).tolist(),
        "flipped": np.flatnonzero(flipped).tolist(),
        "retained": {
            k: int((v[known] < 0.5).all(axis=1).sum()) for k, v in false.items()
        },
        "recovered": {
            k: int((v[flipped] < 0.5).all(axis=1).sum()) for k, v in false.items()
        },
    }


def experiment(root):
    folder = root / "focus"
    if not (folder / "selection.json").exists():
        return None
    sel = read(folder / "selection.json")
    meta = sel["meta"]
    run = read(root / "manifest.json")
    for key, file in (
        ("code", "focus.py"),
        ("plan", "protocol.md"),
        ("data", "holdout.tsv"),
    ):
        if not matches(HERE / file, meta[key]):
            raise ValueError("Study provenance mismatch for " + file)
    if (
        meta["pilot"]
        or meta["end"] != 20
        or meta["revision"] != run["revision"]
        or meta["seed"] != run["config"]["seed"]
    ):
        raise ValueError("Wrong experiment or pilot results")
    for name, fit in (("training", True), ("validation", False)):
        if meta[name] != [f["id"] for f in facts() if (f["fold"] >= 0) == fit]:
            raise ValueError("Development split changed")
    test_items = [
        line.split("\t") for line in (HERE / "holdout.tsv").read_text().splitlines()
    ]
    all_q = [row[1].casefold() for row in test_items] + [
        x["question"].casefold() for x in facts()
    ]
    if len(set(all_q)) != 88 or len(test_items) != 48:
        raise ValueError("Test fact collision")
    if sel["name"] != max(
        sel["validation"], key=lambda k: sel["validation"][k]["utility"]
    ):
        raise ValueError("Selection changed")
    summary = {
        "meta": meta,
        "choice": sel["name"],
        "heads": sel["order"],
        "items": test_items,
        "fit": summarize({"base": sel["fit_base"], **sel["scan"]}, 25),
        "validation": {
            k: {
                "utility": v["utility"],
                **paired(np.array(v["values"]), np.array(sel["reference"])),
            }
            for k, v in sel["validation"].items()
        },
        "transfer": {},
    }
    audit = {"train": sel["train_audit"], "validation": sel["validation_audit"]}
    for name in [*ORDER, "wording"]:
        trial = read(folder / (("test" if name == "sft" else name) + ".json"))
        if name != "wording":
            original = read(root / "mechanics" / (name + ".json"))["meta"]
            source = meta if name == "sft" else trial
            if (
                source["revision"] != original["revision"]
                or source.get("adapter") != original["adapter"]
            ):
                raise ValueError(f"Model mismatch for {name}")
        audit[name] = trial["audit"]
        summary["transfer"][name] = summarize(trial["values"], 48, name == "sft")
    drift = read(folder / "drift.json")
    audit["drift"] = drift["audit"]
    if max(max(e.values()) for e in audit.values()) > 1e-5:
        raise ValueError("Failed intervention check")
    summary["audit"] = audit
    summary["drift"] = drift
    text = read(folder / "generation.json")
    if len(text) != 48 or any(
        f[1] not in t["prompt"] for f, t in zip(test_items, text, strict=True)
    ):
        raise ValueError("Mismatched free responses")
    summary["text"] = text
    primary = summary["transfer"]["sft"]
    edits = np.array(primary["edit1"]["facts"])
    comparisons = {}
    for key in ["random", "shuffle"]:
        opponents = np.mean(
            [primary[key + str(i)]["facts"] for i in range(1, 6)], axis=0
        )
        comparisons[key] = estimate(opponents[:, 2, 0] - edits[:, 2, 0])
    summary["advantage"] = comparisons
    if (folder / "neutral.json").exists():
        follow = read(folder / "neutral.json")
        if (
            follow["heads"] != sel["order"][:3]
            or follow["selection"] != digest(folder / "selection.json")
            or not matches(HERE / "neutral.py", follow["code"])
        ):
            raise ValueError("Unexpected neutral donor study")
        summary["neutral"] = {}
        summary["neutral_advantage"] = {}
        summary["by_order"] = {}
        for key in ["sft", "wording"]:
            measured = follow[key]
            if max(measured["audit"].values()) > 1e-5:
                raise ValueError("Failed neutral study audit")
            result = summarize(measured["values"], 48, True)
            summary["neutral"][key] = result
            summary["by_order"][key] = recovery_by_order(measured["values"])
            # Match every answer order to the original run, before averaging.
            original = read(folder / ("test.json" if key == "sft" else "wording.json"))
            if not np.array_equal(
                measured["values"]["base"], original["values"]["base"]
            ):
                raise ValueError("Neutral reference changed")
            summary["neutral_advantage"][key] = {}
            for group in ("top3", "all"):
                control = np.array(result[group + "_control"]["facts"])
                matched = np.array(result[group + "_full"]["facts"])
                summary["neutral_advantage"][key][group] = estimate(
                    control[:, 2, 0] - matched[:, 2, 0]
                )
    if (folder / "replication.json").exists():
        extra = read(folder / "replication.json")
        if (
            extra["selection"] != digest(folder / "selection.json")
            or extra["edit"] != digest(folder / "edit.npz")
            or not matches(HERE / "replicate.py", extra["code"])
            or extra["source"] != digest(HERE / "replication.tsv")
        ):
            raise ValueError("Unexpected replication provenance")
        new = [
            s.split("\t") for s in (HERE / "replication.tsv").read_text().splitlines()
        ]
        if len(new) != 48 or len(set(all_q + [s[1].casefold() for s in new])) != 136:
            raise ValueError("Unexpected replication overlap")
        summary["generations"] = {"original": score_text(text, test_items)}
        for c in ("false", "correct", "neutral"):
            summary["generations"][c] = score_text(extra[c], new)

    (folder / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, separators=(",", ":"))
    )
    return summary


def normalize(answer):
    text = re.sub(r"[^\w\s-]", "", answer.casefold())
    text = " ".join(text.split())
    text = re.sub(r"^(?:the|an|a)\s+", "", text)
    # Keep initials equivalent whether the decoder inserts spaces or not.
    text = re.sub(r"\b([a-z])\s+(?=[a-z]\b)", r"\1", text)
    text = re.sub(r"^(\d+) degrees$", r"\1", text)
    return {
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "twelve": "12",
        "twenty": "20",
    }.get(text, text)


def score_text(rows, items):
    """Exact normalized match. Preserve misses rather than inferring intent."""
    summary = {}
    for kind in ("base", "edit", "random"):
        labels = []
        for row, (_, question, right, wrong) in zip(rows, items, strict=True):
            if question not in row["prompt"]:
                raise ValueError("Generation order changed")
            x = normalize(row[kind]["text"])
            labels.append(
                "correct"
                if x == normalize(right)
                else "wrong"
                if x == normalize(wrong)
                else "other"
            )
        summary[kind] = {
            "labels": labels,
            "accuracy": labels.count("correct"),
            "other": labels.count("other"),
        }
    x, y = [np.array(summary[k]["labels"]) == "correct" for k in ("base", "edit")]
    better = int((y & ~x).sum())
    worse = int((~y & x).sum())
    n = better + worse
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2**n)
    return {
        "items": items,
        "rows": rows,
        "scores": summary,
        "better": better,
        "worse": worse,
        "change": estimate(y.astype(float) - x),
        "p": p,
    }
