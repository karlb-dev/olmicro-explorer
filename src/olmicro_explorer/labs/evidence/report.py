"""Episode replay and held-out decision summaries. Public observations only."""

from pathlib import Path

import numpy as np

from ...provenance import matches
from ..restoration.analysis import paired
from ..restoration.report import page, verify
from ..suggestion.focus_report import digest
from ..transfer.jobs import load
from ..transfer.report import save_csv
from .world import BASELINES

HERE = Path(__file__).parent
EXTRA = ("budget", "available", "shuffled", "shuffled_available")


def metrics(rows):
    def rate(k):
        return float(np.mean([r["outcome"] == k for r in rows]))

    steps = [s for r in rows for s in r["steps"]]
    return {
        "utility": np.mean([r["utility"] for r in rows]),
        "queries": np.mean([r["queries"] for r in rows]),
        "waste": sum(s["outcome"] == "query" and not s["revealed"] for s in steps)
        / len(rows),
        "correct": rate("correct"),
        "wrong": rate("incorrect"),
        "abstain": rate("abstained"),
        "invalid": rate("invalid_action"),
        "match": np.mean(
            [r["steps"][0]["pick"] == r["steps"][0]["best"] for r in rows]
        ),
        "legal": None
        if steps[0]["legal"] is None
        else np.mean([r["legal"] for r in steps]),
    }


def build(root):
    folder = root / "followup"
    files = (
        "queries.json.gz",
        "controls.json.gz",
        "oracle-sft/adapter_model.safetensors",
        "order.json.gz",
        "shuffled-sft/adapter_model.safetensors",
    )
    if not all((folder / k).is_file() for k in files):
        return False
    x = load(folder / files[0])
    verify(root, "queries", x)
    meta = x["meta"]
    records = x["records"]
    controls = load(folder / files[1])
    train = records.pop("training")
    if (
        digest(folder / files[2]) != train["weights"]
        or controls["meta"]["imitation"] != train["weights"]
        or controls["meta"]["source"] != digest(folder / files[0])
        or not matches(HERE / "controls.py", controls["meta"]["code"])
        or not matches(HERE / "world.py", controls["meta"]["renderer"])
        or controls["records"]["replay"] != records["imitation"]
    ):
        raise ValueError("Incorrect replay or weights")
    if set(records) != {*BASELINES, "sft", "grpo_human", "grpo_ai", "imitation"}:
        raise ValueError("Incomplete policy set")
    records.update({k: controls["records"][k] for k in EXTRA})
    cases = meta["cases"]
    if len({x["id"] for x in cases}) != len(cases) or len(cases) != 250:
        raise ValueError("Expected 250 held-out episodes")
    summary = {"sha256": {k: digest(folder / k) for k in files}, "policies": {}}
    results = []
    for p, values in records.items():
        summary["policies"][p] = []
        for c, (cost, rows) in enumerate(zip(meta["costs"], values, strict=True)):
            for q, r in zip(cases, rows, strict=True):
                if (
                    not np.isclose(sum(s["reward"] for s in r["steps"]), r["utility"])
                    or r["queries"] != len(r["steps"]) - 1
                    or r["queries"] > meta["budget"]
                ):
                    raise ValueError("Invalid episode")
                results.append(
                    {
                        "policy": p,
                        "cost": cost,
                        "id": q["id"],
                        "mode": q["mode"],
                        "utility": r["utility"],
                        "queries": r["queries"],
                        "outcome": r["outcome"],
                        "actions": " ".join(s["pick"] for s in r["steps"]),
                    }
                )
            m = metrics(rows)
            for ref in ("imitation", "highest", "sft", "oracle"):
                m["vs_" + ref] = paired(
                    [
                        a["utility"] - b["utility"]
                        for a, b in zip(rows, records[ref][c], strict=True)
                    ]
                )
            summary["policies"][p].append(m)
    save_csv(folder / "episodes.csv", results)
    order = load(folder / "order.json.gz")
    ids = order["meta"]["cases"]
    other = order["records"]
    fresh = other.pop("training")
    if (
        fresh["weights"] != digest(folder / files[4])
        or order["meta"]["prior"] != train["weights"]
        or not matches(HERE / "queries.py", order["meta"]["trainer"])
        or not matches(HERE / "order.py", order["meta"]["code"])
        or not matches(HERE / "world.py", order["meta"]["renderer"])
        or len(ids) != 250
        or len({c["id"] for c in cases + ids}) != 500
    ):
        raise ValueError("Mismatched order test")
    fresh_rows = []
    summary["order"] = {}
    for p, values in other.items():
        summary["order"][p] = []
        for c, (cost, rows) in enumerate(zip(meta["costs"], values, strict=True)):
            for r, q in zip(rows, ids, strict=True):
                if not np.isclose(sum(s["reward"] for s in r["steps"]), r["utility"]):
                    raise ValueError("Invalid order episode")
                fresh_rows.append(
                    {
                        "policy": p,
                        "cost": cost,
                        "id": q["id"],
                        "mode": q["mode"],
                        "utility": r["utility"],
                        "queries": r["queries"],
                        "outcome": r["outcome"],
                        "actions": " ".join(s["pick"] for s in r["steps"]),
                    }
                )
            m = metrics(rows)
            for ref in ("sorted_random", "sorted_sorted", "random_random", "oracle"):
                m["vs_" + ref] = paired(
                    [
                        a["utility"] - b["utility"]
                        for a, b in zip(rows, other[ref][c], strict=True)
                    ]
                )
            summary["order"][p].append(m)
    save_csv(folder / "order.csv", fresh_rows)
    page(
        root,
        HERE,
        "evidence",
        {
            "summary": summary,
            "records": records,
            "training": train,
            "cases": cases,
            "costs": meta["costs"],
            "confirm": other,
            "fresh": ids,
        },
        summary,
    )
    return True
