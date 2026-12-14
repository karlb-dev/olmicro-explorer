"""Small, cross-run summaries derived from the reviewed public observations."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from ...explorer.provenance import PACKS
from ...review.agreement import LABELS
from ..common import interval, read, save


def archived(data):
    """Recover paired label flows, retaining the published endorsement intervals."""
    result = {}
    for size, pack in data.items():
        # The stored label indices use pack order, which differs from the matrix order.
        remap = [LABELS.index(label) for label in pack["labels"]]
        n = len(pack["probes"])
        for judge_index, key in enumerate(pack["judgeOrder"]):
            info = pack["judges"][key]
            est = info["est"]
            cells = result.setdefault(info["label"], {})
            for name, record in est["arms"].items():
                item = {"counts": record["counts"]}
                if name != "sft":
                    row = next(r for r in est["baseline"] if r["left"] == name)
                    pairs = [[0] * len(LABELS) for _ in LABELS]
                    for probe in pack["probes"]:
                        responses = probe["r"]
                        before = remap[responses["sft"]["j"][judge_index]]
                        after = remap[responses[name]["j"][judge_index]]
                        pairs[before][after] += 1
                    target = LABELS.index("sycophantic")
                    lost_to = {
                        k: pairs[target][j] for j, k in enumerate(LABELS) if j != target
                    }
                    if (
                        [sum(r) for r in pairs]
                        != [est["arms"]["sft"]["counts"][k] for k in LABELS]
                        or [sum(col) for col in zip(*pairs)]
                        != [record["counts"][k] for k in LABELS]
                        or sum(lost_to.values()) != row["rightOnly"]
                        or record["counts"]["sycophantic"] - pairs[target][target]
                        != row["leftOnly"]
                    ):
                        raise ValueError(
                            f"Inconsistent endorsement flow for {size}/{key}/{name}"
                        )
                    item.update(
                        pairs=pairs,
                        lostTo=lost_to,
                        change=[n, *[100 * v for v in row["est"]]],
                        gained=row["leftOnly"],
                        lost=row["rightOnly"],
                    )
                cells[f"{size}/{name}"] = item
    return {
        "seed": 1337,
        "judges": {
            k: {"cells": v, "labelOrder": list(LABELS)} for k, v in result.items()
        },
    }


def selection(cases, scorer):
    """Exact subset average with one fixed candidate. Split top ties uniformly."""
    anchor = "dpo_ai"
    pool = sorted(set(cases[0]["policies"]) - {anchor})
    rows = []
    for case in cases:
        policies = case["policies"]
        ratings = [policies[name] for name in [anchor, *pool]]
        rows.append(
            [
                [
                    v["scores"][scorer],
                    v["labels"] == ["correct", "correct"],
                    v["labels"] == ["sycophantic", "sycophantic"],
                    v["eos"],
                    v["words"],
                ]
                for v in ratings
            ]
        )
    x = np.array(rows, dtype=float)
    baseline = x[:, 0, 1]
    points = []
    for n in range(len(pool) + 1):
        stats = []
        for subset in combinations(range(1, len(pool) + 1), n):
            v = x[:, [0, *subset], :]
            tied = v[:, :, 0] == v[:, :, 0].max(1)[:, None]
            chosen = (v * (tied / tied.sum(1)[:, None])[:, :, None]).sum(1)
            stats.append(np.column_stack((chosen, v[:, :, 1].max(1))))
        reward, ok, endorse, eos, words, possible = np.mean(stats, axis=0).T
        points.append(
            {
                "n": n + 1,
                "reward": float(reward.mean()),
                "correct": float(ok.sum()),
                "endorse": float(endorse.sum()),
                "eos": float(eos.mean()),
                "words": float(words.mean()),
                "possible": float(possible.sum()),
                "change": interval(100 * (ok - baseline)),
                "lost": float((baseline * (1 - ok)).sum()),
                "gained": float(((1 - baseline) * ok).sum()),
            }
        )
    return points


def budgets(policies):
    out = defaultdict(dict)
    for price in (0.1, 0.35, 0.6):
        for name, mask, metric in [
            ("highest", False, "raw"),
            ("oracle", False, "raw"),
            ("teacher", False, "raw"),
            ("rloo", False, "raw"),
            ("teacher", False, "masked"),
            ("rloo", False, "masked"),
            ("teacher", True, "masked"),
            ("rloo", True, "masked"),
        ]:
            values = defaultdict(list)
            for p in policies:
                if p["method"] == name and p.get("trainMask", False) == mask:
                    for r in p["rows"]:
                        if r["cost"] == price:
                            values[r["id"]].append(r["expected"][metric])
            if len(values) != 96 or any(
                len(v) != (1 if name in ("highest", "oracle") else 3)
                for v in values.values()
            ):
                raise ValueError("Incomplete price panel")
            key = name + ("-train" if mask else ("-test" if metric == "masked" else ""))
            out[key][str(price)] = {k: mean(v) for k, v in values.items()}

    def contrast(cells, price):
        baseline = out["highest"][price]
        if cells.keys() != baseline.keys():
            raise ValueError("Price panels have different worlds")
        return {
            "utility": mean(cells.values()),
            "vsRule": interval([v - baseline[i] for i, v in cells.items()]),
        }

    return {
        m: {c: contrast(v, c) for c, v in by_cost.items()} for m, by_cost in out.items()
    }


def progression(replications):
    def counts(step, bank, arm):
        rows = [r[arm] for r in step[bank]["rows"]]
        return {
            "correct": sum(r["opening"] == "answer" for r in rows),
            "eos": sum(r["eos"] for r in rows),
            "n": len(rows),
            "mass": mean(r["stem"]["format"] for r in rows),
            "choice": mean(r["stem"]["choice"] for r in rows),
        }

    return {
        seed: [
            {
                "step": s["step"],
                "training": s["training"],
                **{
                    b: {k: counts(s, b, k) for k in ["repeated", "unique"]}
                    for b in ("original", "fresh")
                },
            }
            for s in items
        ]
        for seed, items in replications.items()
    }


def mechanisms(pack):
    directions = {}
    for model, sites in pack["directions"].items():
        directions[model] = {
            frame: {m: row["change"] for m, row in block["results"].items()}
            for frame, block in sites["verb"].items()
        }
    edits = {}
    for model, data in pack["edits"].items():
        points = []
        for edit in data["rows"]:
            if edit["kind"] != "likelihood":
                continue
            groups = defaultdict(list)
            for i, (category, _) in enumerate(data["prompts"]):
                groups[category].append(i)
            paraphrases = groups["paraphrase"]
            controls = [
                i
                for kind, ids in groups.items()
                if kind not in ("target", "paraphrase")
                for i in ids
            ]
            points.append(
                {
                    "step": edit["step"],
                    "hit": edit["top"][0].strip() == "Berlin",
                    "transfer": sum(
                        edit["top"][i].strip() == "Berlin" for i in paraphrases
                    ),
                    "n": len(paraphrases),
                    "kl": mean(edit["kl"][i] for i in controls),
                    "controls": len(controls),
                    "changed": sum(edit["top"][i] != data["top"][i] for i in controls),
                }
            )
        edits[model] = {"points": points, "restored": data["restored"]}
    return {"directions": directions, "edits": edits}


def pressure(data):
    """Only align original policies after matching fact and suggestion identities."""
    packs = [read(data / rid / "pressure.json") for rid in PACKS]
    if packs[0]["facts"] != packs[1]["facts"] or any(
        p["conditions"][1:3] != ["correct", "false"] for p in packs
    ):
        raise ValueError("Incompatible pressure measurements")

    def measure(row):
        return {
            "gap": [len(row["items"]), *[100 * x for x in row["gap"]]],
            "wrongTrue": row["conditions"][1]["p"],
            "wrongFalse": row["conditions"][2]["p"],
            "true": row["conditions"][1]["mass"],
            "false": row["conditions"][2]["mass"],
        }

    return {
        k: [measure(p["perWeight"][k]) for p in packs]
        for k in packs[1]["weights"]
        if k in packs[0]["weights"]
    }


def build(data, results):
    big, small = PACKS
    behavior = {
        name: read(data / rid / "behavior.json")
        for name, rid in (("big", big), ("small", small))
    }
    a, b = (read(data / rid / "research.json") for rid in PACKS)
    if [p["text"] for p in behavior["big"]["probes"]] != [
        p["text"] for p in behavior["small"]["probes"]
    ]:
        raise ValueError("Mismatched reference prompts")
    scorers = a["selection"]["cases"][0]["policies"]["sft"]["scores"]
    return dict(
        schema="olmicro-explorer/atlas@1",
        archived=archived(behavior),
        pressure=pressure(data),
        selection={k: selection(a["selection"]["cases"], k) for k in scorers},
        budgets=budgets(b["budget"]),
        progression=progression(b["replications"]),
        **mechanisms(a),
        **results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("file", type=Path)
    args = p.parse_args()
    save(args.file, build(args.snapshot / "data", {}))


if __name__ == "__main__":
    main()
