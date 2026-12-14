"""Compare the additional measurements shared by fresh and reference runs."""

import gzip
import json

import numpy as np

from .store import read


def winners(p):
    tied = (p == p.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return np.where(tied, -1, p.argmax(axis=1))


def choices(a, b):
    """A tie on either side makes a comparison ineligible for a reversal."""
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid or mismatched probability arrays")
    x, y = winners(a), winners(b)
    both = (x >= 0) & (y >= 0)
    return {
        "presentations": len(x),
        "untied": int(both.sum()),
        "reversals": int((both & (x != y)).sum()),
        "tie_transitions": int(((x == -1) != (y == -1)).sum()),
        "tied_both": int(((x == -1) & (y == -1)).sum()),
        "max_abs_error": float(np.abs(a - b).max()),
    }


def reading(root, reference, name, policies):
    def scores(values):
        if name == "holdout":
            # Two orders for each of five tasks on each card.
            p = np.array(values)[:, :, :, 0].reshape(-1)
            return np.column_stack((p, 1 - p))
        # The stored four-choice scores are already rotated back to item order.
        return np.array([v["p"] for row in values for v in row])

    path = "reading/" + name + ".json"
    a, b = read(root / path), read(reference / path)
    for key in ("revision", "source", "items", "weights", "batch", "size"):
        if a[key] != b[key]:
            raise ValueError(f"Incompatible {name} inputs: {key}")
    details = {
        p: choices(scores(a["values"][p]), scores(b["values"][p])) for p in policies
    }
    totals = {
        key: sum(row[key] for row in details.values())
        for key in (
            "presentations",
            "untied",
            "reversals",
            "tie_transitions",
            "tied_both",
        )
    }
    return {
        "devices": [a["device"], b["device"]],
        "source_changes": [k for k in ("runner", "code") if a.get(k) != b.get(k)],
        "policies": details,
        **totals,
    }


def mechanics(root, reference, name):
    stem = "mechanics/" + name
    a, b = read(root / (stem + ".json")), read(reference / (stem + ".json"))
    code = [item["meta"].pop("code") for item in (a, b)]
    for item in (a, b):
        item.pop("seconds")
    with (
        np.load(root / (stem + ".npz")) as x,
        np.load(reference / (stem + ".npz")) as y,
    ):
        arrays = set(x.files) == set(y.files) and all(
            np.array_equal(x[k], y[k]) and x[k].dtype == y[k].dtype for k in x.files
        )
    return {
        "measurements_equal": a == b,
        "arrays_equal": arrays,
        "source_changed": code[0] != code[1],
    }


def compare_studies(root, reference):
    from ..evaluation.held_out import POLICIES

    result = {
        name: reading(root, reference, name, POLICIES)
        for name in ("answerability", "holdout")
    }
    result["mechanics"] = {
        name: mechanics(root, reference, name) for name in ("base", *POLICIES)
    }
    path = "reward_lab/scores.json.gz"
    if (root / path).exists():
        with gzip.open(root / path) as first, gzip.open(reference / path) as second:
            a, b = json.load(first), json.load(second)
        code_changed = a.pop("code") != b.pop("code")
        result["reward_holdout"] = {
            "pairs": len(a["ids"]),
            "models": len(a["models"]),
            "scores_equal": a == b,
            "source_changed": code_changed,
        }
    return result
