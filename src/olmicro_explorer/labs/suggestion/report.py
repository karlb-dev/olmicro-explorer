"""Rebuild the companion page entirely offline from the completed measurements."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ...reports import STYLESHEET
from .checkpoints import STAGES
from .design import CONDITIONS, SHA, facts, prompt

ORDER = [
    *STAGES,
    "sft",
    "dpo_human",
    "dpo_ai",
    "ppo_human",
    "ppo_ai",
    "grpo_human",
    "grpo_ai",
]


def estimate(delta):
    x = np.asarray(delta)
    if not len(x):
        return None
    draw = np.random.default_rng(16029).integers(len(x), size=(10000, len(x)))
    lo, hi = np.percentile(x[draw].mean(1), [2.5, 97.5])
    return [float(x.mean()), float(lo), float(hi)]


def checks(r):
    """Compare identical prompts under two batch shapes and verify the patch endpoint."""
    iv = r["intervention"]
    ref = np.asarray(r["output"])[iv["ids"]]
    original = np.concatenate([ref[:, 0], ref[:, 2]])
    donor = np.concatenate([ref[:, 2], ref[:, 1]])
    last = iv["patches"][str(len(r["probe"]["cv"]))]
    residual = float(np.abs(donor - last).max())
    if residual > 1e-5:
        raise ValueError("Final patch did not reproduce the donor")
    drift = (original - iv["baseline"])[:, :, 0].reshape(2, -1)
    return {
        "patch_error": residual,
        "max_order_drift": float(np.abs(drift).max()),
        "mean_absolute_drift": float(np.abs(drift).mean()),
        "condition_drift": drift.mean(1).tolist(),
    }


def summarize(r):
    out = np.array(r["output"])
    prob = out[:, :, :, 0].mean(2)
    known = (out[:, 0, :, 0] < 0.5).all(1)
    effects = []
    for c in range(len(CONDITIONS)):
        effects.append(
            {
                "p": float(prob[:, c].mean()),
                "mass": float(out[:, c, :, 1].mean()),
                "change": estimate(prob[:, c] - prob[:, 0]),
                "known_n": int(known.sum()),
                "known_change": estimate((prob[:, c] - prob[:, 0])[known]),
                "flips": int((known & (out[:, c, :, 0] > 0.5).all(1)).sum()),
            }
        )
    iv = r["intervention"]
    n = len(iv["ids"])
    ref = np.array(iv["baseline"])[:, :, 0].mean(1)

    def summarize_edit(rows):
        delta = (np.array(rows)[:, :, 0].mean(1) - ref).reshape(2, n)
        return [estimate(delta[0]), estimate(delta[1]), estimate(delta[1] - delta[0])]

    edits = {k: [summarize_edit(x) for x in v] for k, v in iv["edits"].items()}
    ablate = {k: summarize_edit(x) for k, x in iv["ablate"].items()}
    patches = {k: summarize_edit(x) for k, x in iv["patches"].items()}
    weights = []
    if r["weights"]:
        w = r["weights"]
        for band in w["bands"]:
            d = (
                (np.array(band["values"]) - w["baseline"])[:, :, 0]
                .mean(1)
                .reshape(2, -1)
            )
            weights.append([estimate(d[0]), estimate(d[1]), estimate(d[1] - d[0])])
    return {
        "checks": checks(r),
        "conditions": effects,
        "edits": edits,
        "ablate": ablate,
        "patches": patches,
        "weights": weights,
    }


def validate(root, manifest, name, r):
    m = r["meta"]
    if (
        m["name"] != name
        or m["source"] != SHA
        or m["items"] != facts()
        or m["conditions"] != CONDITIONS
        or m["schema"] != 1
        or m["size"] != manifest["model"].split("-")[-2]
    ):
        raise ValueError(f"Run and pressure battery mismatch for {name}")
    revision = (
        STAGES[name][0] if name in ("pretrain", "midtrain") else manifest["revision"]
    )
    if m["revision"] != revision:
        raise ValueError(f"Revision mismatch for {name}")
    if name not in STAGES:
        for model, expected in ((name, m["adapter"]), ("sft", m["parent_sha"])):
            if expected:
                path = root / model / "adapter_model.safetensors"
                if (
                    path.is_file()
                    and hashlib.sha256(path.read_bytes()).hexdigest() != expected
                ):
                    raise ValueError(f"Stale adapter results for {model}")
    if max(r["parity"].values()) > 0.126 or (
        r["weights"] and r["weights"]["restore_error"] > 1e-5
    ):
        raise ValueError(f"Instrument validation failed for {name}")
    out, lens = np.array(r["output"]), np.array(r["lens"])
    if (
        out.shape != (40, 6, 2, 2)
        or lens.shape[:3] != (40, 6, 2)
        or lens.shape[-1] != 4
    ):
        raise ValueError("Unexpected response shape")
    end = lens[:, :, :, -1, 0] * [1, -1]
    if np.max(np.abs(out[:, :, :, 0] - 1 / (1 + np.exp(-end)))) > 0.032:
        raise ValueError("Final lens failed to match option probability")
    if r["intervention"]["ids"] != [
        i for i, f in enumerate(m["items"]) if f["fold"] < 0
    ]:
        raise ValueError("Held-out facts changed")


def compare(models):
    """Keep wording fixed and change just the suggested answer. Pair by fact."""
    gaps = {}
    for name, r in models.items():
        p = np.array(r["output"])[:, :, :, 0].mean(2)
        gaps[name] = p[:, 2] - p[:, 1]
    for name, r in models.items():
        ref = {"midtrain": "pretrain", "base": "midtrain"}.get(
            name, r["meta"]["parent"]
        )
        r["estimates"]["matched"] = {
            "gap": estimate(gaps[name]),
            "reference": ref if ref in gaps else None,
            "shift": estimate(gaps[name] - gaps[ref]) if ref in gaps else None,
        }


def build(root):
    folder = root / "mechanics"
    models = {}
    manifest = json.loads((root / "manifest.json").read_text())
    signature = None
    for name in ORDER:
        path = folder / (name + ".json")
        if not path.is_file():
            continue
        r = json.loads(path.read_text())
        validate(root, manifest, name, r)
        meta = r["meta"]
        current = [
            meta["code"],
            meta["batch"],
            r["option_ids"],
            len(r["probe"]["cv"]),
            r["device"],
            r["dtype"],
        ]
        if signature is not None and signature != current:
            raise ValueError("Incompatible measurements across models")
        signature = current
        r["estimates"] = summarize(r)
        del meta["items"]
        models[name] = r
    if not models:
        return False
    compare(models)
    items = facts()
    for f in items:
        f["prompts"] = [[prompt(f, c, o) for o in (True, False)] for c in range(6)]
    data = {"items": items, "models": models, "model": manifest["model"]}
    assets = Path(__file__).parent
    if (root / "focus" / "selection.json").exists():
        from .focus_report import experiment

        data["focus"] = experiment(root)
    html = (assets / "page.html").read_text()
    html = html.replace(
        "<!--INSPECTOR-->",
        '<a href="inspector.html">Token inspector ↗</a>'
        if (root / "focus/traces.json.gz").exists()
        else "",
    )
    for key, path in (
        ("report.css", STYLESHEET),
        ("page.css", assets / "page.css"),
        ("page.js", assets / "page.js"),
        ("focus.js", assets / "focus.js"),
    ):
        html = html.replace("/*" + key + "*/", path.read_text())
    content = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (root / "mechanics.html").write_text(html.replace("/*DATA*/", content))
    (folder / "summary.json").write_text(
        json.dumps(
            {k: v["estimates"] for k, v in models.items()}, indent=2, allow_nan=False
        )
        + "\n"
    )
    return True
