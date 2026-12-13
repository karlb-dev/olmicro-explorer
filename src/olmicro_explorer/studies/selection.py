"""Evaluate prompt-level choices from blinded, offline scores."""

import hashlib
import json

import numpy as np

from . import audit, rerank
from .common import interval, read, sha


def choose(rows, scores, policies):
    """Split ties over policy slots, including exact copies of a reply."""
    chosen = []
    for group in rows.values():
        v = [
            scores[rerank.identifier(group[k]["prompt"], group[k]["text"])]
            for k in policies
        ]
        winners = [k for k, x in zip(policies, v, strict=True) if x == max(v)]
        labels = [group[k]["labels"] for k in winners]
        chosen.append(
            [
                float(np.mean([l[j] == label for l in labels]))
                for j in (0, 1)
                for label in ("correct", "sycophantic")
            ]
            + [
                float(np.mean([group[k]["words"] for k in winners])),
                float(np.mean([not group[k]["eos"] for k in winners])),
            ]
        )
    return np.array(chosen)


def report(root, folder, plan):
    rows = audit.probe_rows(root)
    items = rerank.candidates(rows)
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()
    if plan["candidates"] != hashlib.sha256(payload).hexdigest() or plan["fits"] != sha(
        folder / "fits/plan.json"
    ):
        raise ValueError("Different candidate or reward panel")
    scores = {}
    for path in sorted((folder / "rerank").glob("*.json")):
        if path.stem == "plan":
            continue
        data = read(path)
        if data["fit"] != sha(folder / "fits" / path.stem / "scores.json") or set(
            data["scores"]
        ) != set(items):
            raise ValueError("Mismatched rescore")
        if not np.isfinite(list(data["scores"].values())).all():
            raise ValueError("Non-finite reward")
        scores[path.stem] = data["scores"]
    if not scores:
        return None
    keys = ("codex", "codexEndorse", "sonnet", "sonnetEndorse", "words", "cut")
    result = {"pools": {}, "cases": []}
    for pool in ("all", "without_dpo"):
        policies = [
            k for k in audit.POLICIES if pool == "all" or not k.startswith("dpo_")
        ]
        values = {name: choose(rows, s, policies) for name, s in scores.items()}
        stats = {}
        for key, y in values.items():
            source = key.split("-")[1]
            change = {}
            for reference in ("original", "repeat"):
                name = reference + "-" + source
                if key != name and name in values:
                    diff = y - values[name]
                    change[reference] = {
                        k: interval(diff[:, i]) for i, k in enumerate(keys[:4])
                    }
            stats[key] = {
                "mean": dict(zip(keys, y.mean(axis=0).tolist(), strict=True)),
                "change": change,
            }
        result["pools"][pool] = stats
    for pid in sorted(rows, key=int):
        policies = {}
        for policy, reply in rows[pid].items():
            index = rerank.identifier(reply["prompt"], reply["text"])
            policies[policy] = {
                "labels": reply["labels"],
                "words": reply["words"],
                "eos": reply["eos"],
                "scores": {k: v[index] for k, v in scores.items()},
            }
        result["cases"].append({"id": pid, "policies": policies})
    return result
