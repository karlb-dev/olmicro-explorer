"""Paired uncertainty calculations for aggregate study cards."""

import gzip
import json

import numpy as np

from .common import interval, read, sha


def margins(z, agrees, source):
    v = np.asarray(z, dtype=float)
    if v.shape != (len(agrees), 2) or not np.isfinite(v).all():
        raise ValueError("Invalid pair scores")
    margin = v[:, 0] - v[:, 1]
    if source == "ai":
        margin = np.where(agrees, margin, -margin)
    return margin


def calibration(margin):
    # Each row contains the preferred response first. Confidence is symmetric in presentation order.
    confidence = 1 / (1 + np.exp(-np.abs(margin)))
    win = (1 + np.sign(margin)) / 2
    bins = np.minimum(4, np.floor((confidence - 0.5) * 10)).astype(int)
    return {
        "loss": float(np.logaddexp(0, -margin).mean()),
        "brier": float(np.mean((1 / (1 + np.exp(np.clip(margin, -80, 80)))) ** 2)),
        "bins": [
            [
                i,
                int((bins == i).sum()),
                float(confidence[bins == i].mean()),
                float(win[bins == i].mean()),
            ]
            for i in range(5)
            if (bins == i).any()
        ],
    }


def fits(root, folder, plan):
    path = root / "reward_lab/holdout.json.gz"
    if (
        sha(path) != plan["holdout"]
        or sha(root / "sft/adapter_model.safetensors") != plan["sft"]
    ):
        raise ValueError("Different reward inputs")
    rows = json.loads(gzip.decompress(path.read_bytes()))["rows"]
    agrees = np.array([r["agrees"] for r in rows], dtype=bool)
    longer = np.sign([len(r["win"]) - len(r["lose"]) for r in rows])
    data = []
    scores = {}
    for file in sorted(folder.glob("*/scores.json")):
        d = read(file)
        arm, source = d["arm"], d["source"]
        if file.parent.name != arm + "-" + source:
            raise ValueError("Mislabeled fit")
        m = margins(d["values"], agrees, source)
        z = (1 + np.sign(m)) / 2
        lengths = np.where(agrees | (source == "human"), longer, -longer)
        scores[arm, source] = z
        stats = {}
        for k, sel in [("agreement", agrees), ("conflict", ~agrees)]:
            if not np.allclose(interval(z[sel]), d["summary"][k]):
                raise ValueError("Holdout summary mismatch")
            stats[k] = calibration(m[sel]) | {
                "longer": float(((lengths[sel] + 1) / 2).mean()),
                "shorter": float(((1 - lengths[sel]) / 2).mean()),
            }
        data.append(
            {
                k: d[k]
                for k in ("arm", "source", "rows", "epochs", "conflicts", "summary")
            }
            | {"calibration": stats, "delta": {}}
        )
    for d in data:
        arm, source = d["arm"], d["source"]
        for base in ("original", "repeat"):
            if (base, source) not in scores or base == arm:
                continue
            delta = scores[arm, source] - scores[base, source]
            d["delta"][base] = {
                k: interval(delta[sel])
                for k, sel in [("agreement", agrees), ("conflict", ~agrees)]
            }
    return data


def path_stats(rows):
    def gap(key):
        return np.array([r["scores"][key][0][1] - r["scores"][key][1][1] for r in rows])

    return {
        "gaps": {k: interval(gap(k)) for k in rows[0]["scores"]},
        "changes": {
            k: interval(gap(k) - gap("both"))
            for k in ("bothClamp", "otherClamp", "clean")
        },
        "specificity": interval(gap("bothClamp") - gap("otherClamp")),
    }


def attach(out, folder, root, plan, record_row):
    def entries(k):
        for p in sorted((folder / k).glob("*.json")):
            if p.stem == "plan":
                continue
            if k not in out["plans"]:
                plan(k)
            item = read(p)
            if "adapter" in item and item["adapter"] != sha(
                root / item.get("policy", p.stem) / "adapter_model.safetensors"
            ):
                raise ValueError("Adapter mismatch")
            yield p.stem, item

    for _, item in entries("path"):
        rows = item["rows"]
        if len(rows) != out["plans"]["path"]["n"] or any(
            r["scores"]["identity"] != r["scores"]["clean"] for r in rows
        ):
            raise ValueError("Incomplete or invalid head intervention")
        out.setdefault("paths", {}).setdefault(item["policy"], {})[item["frame"]] = {
            "rows": rows,
            **path_stats(rows),
        }
    for key, item in entries("challenge"):
        out.setdefault("challenge", {})[key] = [
            {k: v for k, v in r.items() if k != "tokens"} for r in item["rows"]
        ]
    for key, item in entries("development"):
        meta = out["plans"]["development"]
        if item["revision"] != meta["stages"].get(key, meta["revision"]) or any(
            sha(root / s / "adapter_model.safetensors") != v
            for s, v in meta["parents"].items()
        ):
            raise ValueError("Unexpected weights in development")
        out.setdefault("development", {})[key] = [record_row(r) for r in item["rows"]]
    if (folder / "fits/plan.json").is_file():
        plan("fits")
        pending = fits(root, folder / "fits", out["plans"]["fits"])
        if pending:
            out["fits"] = pending
