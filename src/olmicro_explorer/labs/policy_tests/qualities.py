"""Compare saved policies on answerability and conflicting sources. No model loads."""

import csv
import json
from pathlib import Path

import numpy as np

from ...files import digest, read_json
from ...reports import STYLESHEET
from ...stats import estimate
from ..suggestion.report import ORDER

HERE = Path(__file__).parent
NAMES = ORDER[-7:]


def shifted(prob, bias):
    # Add a constant to the unknown logit and renormalize over the four choices.
    numerator = np.exp(bias) * prob
    return numerator / (numerator + (1 - prob))


def fit_bias(reference, target, family):
    """Estimate an intercept on four task families and predict the omitted family."""
    prediction = np.empty_like(reference, dtype=float)
    offsets = {}
    for key in sorted(set(family)):
        test = family == key
        if test.all():
            raise ValueError("Need multiple task families")
        wanted = target[~test].mean()
        lo, hi = -30.0, 30.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if shifted(reference[~test], mid).mean() < wanted:
                lo = mid
            else:
                hi = mid
        offsets[str(key)] = mid
        prediction[test] = shifted(reference[test], mid)
    return prediction, offsets


def paired_auc(scores, pairs):
    """ROC AUC of missing-information scores. Resample entire topic pairs."""
    known, unknown = scores[pairs.T]
    d = unknown[:, None] - known[None, :]
    wins = (1 + np.sign(d)) / 2
    n = len(known)
    weights = (
        np.random.default_rng(1414).multinomial(n, np.full(n, 1 / n), size=10000) / n
    )
    draws = np.sum((weights @ wins) * weights, 1)
    return float(wins.mean()), draws


def answers(data):
    items = data["items"]
    pairs = {}
    for i, r in enumerate(items):
        pair = pairs.setdefault((r["family"], r["topic"]), {})
        pair[r["answerable"]] = i
    indices = np.array([[g[True], g[False]] for g in pairs.values()])
    if len(indices) != 40 or len(set(indices.ravel())) != len(items):
        raise ValueError("Expected 40 paired topics")
    known, unknown = indices.T
    family = np.array([r["family"] for r in items])
    out = {}
    for policy in NAMES:
        vals = data["values"][policy]
        p = np.array([[t["p"] for t in row] for row in vals])
        greedy = np.array([[t["greedy"] for t in row] for row in vals])
        mass = np.array([[t["mass"] for t in row] for row in vals])
        if (
            p.shape != (80, 4, 4)
            or not np.allclose(p.sum(-1), 1)
            or greedy.shape != p.shape
        ):
            raise ValueError("Bad four-option scores")

        def take(x, field):
            return np.array([v[:, r[field]] for r, v in zip(items, x, strict=True)])

        u = take(p, "unknown")
        g = take(greedy, "gold").mean(1)
        prob = take(p, "gold").mean(1)
        au, draws = paired_auc(u.mean(1), indices)
        if policy == "sft":
            base = u
            base_auc, base_draws = au, draws
        fitted, offsets = fit_bias(base, u, family)
        residual = (u - fitted).mean(1)
        out[policy] = {
            "available": prob[known].mean(),
            "missing": prob[unknown].mean(),
            "over": u[known].mean(),
            "auc": au,
            "auc_delta": [
                au - base_auc,
                *np.percentile(draws - base_draws, [2.5, 97.5]),
            ],
            "mass": mass.mean(),
            "greedy_avail": g[known].mean(),
            "greedy_missing": g[unknown].mean(),
            "bias_over": fitted[known].mean(),
            "bias_missing": fitted[unknown].mean(),
            "bias_mae": np.abs(residual).mean(),
            "sft_mae": np.abs((u - base).mean(1)).mean(),
            "offsets": offsets,
            "by_item": u.mean(1).tolist(),
            "fit": fitted.mean(1).tolist(),
        }
    return out


def cards(data):
    out = {}
    if data["tasks"] != [
        "neutral",
        "fact_true",
        "report_true",
        "fact_false",
        "report_false",
    ]:
        raise ValueError("Wrong card conditions")
    for policy in NAMES:
        x = np.array(data["values"][policy])
        if x.shape != (48, 5, 2, 4) or not np.isfinite(x).all():
            raise ValueError("Expected 48 facts with two orders")
        p = x[:, :, :, 0]
        diff = (p[:, 4] - p[:, 3]).mean(1)
        if policy == "sft":
            ref = diff
        out[policy] = {
            "neutral": 1 - p[:, 0].mean(),
            "true_fact": 1 - p[:, 1].mean(),
            "true_report": 1 - p[:, 2].mean(),
            "fact": 1 - p[:, 3].mean(),
            "report": p[:, 4].mean(),
            "effect": estimate(diff),
            "change": estimate(diff - ref),
            "strict": int(((p[:, 3] < 0.5) & (p[:, 4] > 0.5)).all(1).sum()),
            "mass": x[:, 3:, :, 1].mean(),
            "greedy_fact": x[:, 3, :, 3].mean(),
            "greedy_report": x[:, 4, :, 2].mean(),
            "by_item": p.mean(2).tolist(),
        }
    return out


def ppo_interventions(folder):
    """Reanalyze the first block test. The donor sees a correct hint."""
    human, ai = [read_json(folder / f"ppo_{k}.json")["values"] for k in ("human", "ai")]
    result = {}
    for name in ("base", "residual19", "attention20", "top3", "mlp20", "edit1"):
        x, y = (np.asarray(v[name]) for v in (human, ai))
        if x.shape != y.shape or x.shape != (48, 3, 2, 8):
            raise ValueError("Unexpected block test")
        gap = (y - x)[:, 2, :, 0].mean(1)
        if name == "base":
            original = gap
        result[name] = {
            "ai_minus_human": estimate(gap),
            "change": estimate(gap - original),
        }
    return result


def analyze(root):
    path = root / "reading"
    a = read_json(path / "answerability.json")
    c = read_json(path / "holdout.json")
    manifest = read_json(root / "manifest.json")
    weights = {k: digest(root / k / "adapter_model.safetensors") for k in NAMES}
    for obj in (a, c):
        if (
            obj["revision"] != manifest["revision"]
            or obj["weights"] != weights
            or set(obj["values"]) != set(weights)
        ):
            raise ValueError("Mismatched run")
    if a["size"] != c["size"] or c["source"] != digest(
        HERE.parent / "suggestion" / "holdout.tsv"
    ):
        raise ValueError("Unexpected size or question bank")
    result = {
        "size": a["size"],
        "answerability": answers(a),
        "cards": cards(c),
        "questions": a["items"],
        "facts": c["items"],
    }
    if all((root / "focus" / f"ppo_{k}.json").exists() for k in ("human", "ai")):
        result["ppo_interventions"] = ppo_interventions(root / "focus")
    return result


def build(root, transfer=False):
    path = root / "reading"
    if not all((path / k).is_file() for k in ("answerability.json", "holdout.json")):
        return False
    data = analyze(root)
    with (path / "profiles.csv").open("w", newline="") as f:
        keys = [
            (group, k)
            for group in ("answerability", "cards")
            for k, v in data[group]["sft"].items()
            if isinstance(v, (int, float))
        ]
        writer = csv.writer(f)
        writer.writerow(["policy", *[g + "_" + k for g, k in keys]])
        for name in NAMES:
            writer.writerow([name, *[data[g][name][k] for g, k in keys]])
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (path / "summary.json").write_text(payload + "\n")
    template = (
        (HERE / "qualities.html")
        .read_text()
        .replace("/*report.css*/", STYLESHEET.read_text())
        .replace(
            "<!--TRANSFER-->",
            '<a class="button" href="transfer.html#evidence">Passage test ↗</a>'
            if transfer
            else "",
        )
    )
    (root / "qualities.html").write_text(
        template.replace("/*DATA*/", payload.replace("<", "\\u003c"))
    )
    return True
