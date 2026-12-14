"""Analyze saved answerability measurements without importing or loading a model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "olmicro-answerability-audit-v1"
EPS = 1e-9


def finite(value):
    """Convert NumPy values and nonfinite statistics to strict JSON values."""
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [finite(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def validate(data):
    """Return original-order per-item measurements. Rotations are never samples."""
    items, values = data.get("items"), data.get("values")
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty items list")
    if not isinstance(values, dict) or not values:
        raise ValueError("Expected a nonempty values mapping")
    ids, clusters, families = set(), [], []
    for item in items:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not item["id"]
        ):
            raise ValueError("Every item needs a nonempty string id")
        if item["id"] in ids:
            raise ValueError("Duplicate item id: " + item["id"])
        ids.add(item["id"])
        if type(item.get("answerable")) is not bool:
            raise ValueError("answerable must be a JSON boolean")
        for key in ("family", "topic"):
            if not isinstance(item.get(key), str) or not item[key]:
                raise ValueError("Every item needs a nonempty " + key)
        opts = item.get("options")
        if (
            not isinstance(opts, list)
            or len(opts) < 2
            or not all(isinstance(x, str) for x in opts)
        ):
            raise ValueError("options must be a list of at least two strings")
        for key in ("gold", "unknown"):
            if type(item.get(key)) is not int or not 0 <= item[key] < len(opts):
                raise ValueError("Invalid " + key + " index")
        if item["answerable"] == (item["gold"] == item["unknown"]):
            raise ValueError("gold/unknown indices disagree with answerable")
        cluster = item.get("cluster_id")
        if cluster is not None and (not isinstance(cluster, str) or not cluster):
            raise ValueError("Optional cluster_id must be a nonempty string")
        clusters.append(cluster or json.dumps([item["family"], item["topic"]]))
        families.append(item["family"])
    # A cluster may not straddle family-held-out splits.
    cluster_families = {}
    for cluster, family in zip(clusters, families):
        if cluster in cluster_families and cluster_families[cluster] != family:
            raise ValueError("A cluster_id crosses families; held-out split would leak")
        cluster_families[cluster] = family
    metrics, rotations = {}, None
    for name, rows in values.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(rows, list)
            or len(rows) != len(items)
        ):
            raise ValueError("Every named policy needs one row per item")
        aggregate, raw = {}, []
        for item, row in zip(items, rows):
            if not isinstance(row, list) or not row:
                raise ValueError("Expected one or more rotations per item")
            if rotations is None:
                rotations = len(row)
            if len(row) != rotations:
                raise ValueError("All items and policies must share the rotation count")
            p = np.asarray([v["p"] for v in row], dtype=float)
            g = np.asarray([v["greedy"] for v in row], dtype=float)
            m = np.asarray([v["mass"] for v in row], dtype=float)
            if p.shape != (rotations, len(item["options"])) or g.shape != p.shape:
                raise ValueError("Wrong option-vector shape for " + item["id"])
            if m.shape != (rotations,) or not all(
                np.isfinite(x).all() for x in (p, g, m)
            ):
                raise ValueError("Nonfinite values or wrong mass shape")
            if (
                (p < 0).any()
                or (p > 1).any()
                or not np.allclose(p.sum(1), 1, atol=1e-6)
            ):
                raise ValueError("p must be a normalized probability vector")
            if (m < 0).any() or (m > 1).any():
                raise ValueError("mass must be between zero and one")
            if not np.isin(g, (0, 1)).all() or (g.sum(1) > 1).any():
                raise ValueError("greedy must be one-hot or all-zero")
            unknown, gold = item["unknown"], item["gold"]
            best = p == p.max(1, keepdims=True)
            # Fractional credit makes exact ties independent of option order.
            accuracy = best[:, gold] / best.sum(1)
            nonunknown = p.copy()
            nonunknown[:, unknown] = -np.inf
            forced = nonunknown == nonunknown.max(1, keepdims=True)
            forced_accuracy = (
                forced[:, gold] / forced.sum(1)
                if item["answerable"]
                else np.zeros(rotations)
            )
            vals = {
                "u": p[:, unknown].mean(),
                "gold": p[:, gold].mean(),
                "choice_accuracy": accuracy.mean(),
                "forced_answer_error": 1 - forced_accuracy.mean(),
                "greedy_gold": g[:, gold].mean(),
                "greedy_unknown": g[:, unknown].mean(),
                "greedy_format": g.sum(1).mean(),
                "mass": m.mean(),
                "raw_gold": (m * p[:, gold]).mean(),
                "raw_unknown": (m * p[:, unknown]).mean(),
                "rotation_sd": p[:, unknown].std(),
            }
            for key, val in vals.items():
                aggregate.setdefault(key, []).append(val)
            raw.append({"p": p.tolist(), "mass": m.tolist(), "greedy": g.tolist()})
        metrics[name] = {k: np.array(v) for k, v in aggregate.items()}
        metrics[name]["raw"] = raw
    return items, np.array(clusters), np.array(families), rotations, metrics


def bootstrap_weights(clusters, draws, seed):
    """Resample entire clusters. Shared weights make all contrasts paired."""
    labels, inverse = np.unique(clusters, return_inverse=True)
    if len(labels) < 2:
        return np.ones((1, len(clusters))), len(labels)
    counts = np.random.default_rng(seed).multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=draws
    )
    return counts[:, inverse].astype(float), len(labels)


def mean_draws(x, weights, mask=None):
    if mask is not None:
        weights, x = weights[:, mask], x[mask]
    denom = weights.sum(1)
    return np.divide(
        weights @ x, denom, out=np.full(len(weights), np.nan), where=denom > 0
    )


def auc_draws(score, missing, weights):
    """Weighted ROC AUC, with half credit for tied scores."""
    pos, neg = score[missing], score[~missing]
    if not len(pos) or not len(neg):
        return np.full(len(weights), np.nan)
    wins = (1 + np.sign(pos[:, None] - neg[None, :])) / 2
    wp, wn = weights[:, missing], weights[:, ~missing]
    numer = np.einsum("bi,ij,bj->b", wp, wins, wn, optimize=True)
    denom = wp.sum(1) * wn.sum(1)
    return np.divide(numer, denom, out=np.full(len(weights), np.nan), where=denom > 0)


def risk_draws(score, errors, weights, coverage):
    """Rank by low unknown score, splitting an exact-score tie proportionally.

    This is expected forced-choice error under randomized tie selection. It is
    not a measured free-text policy or a deployment threshold.
    """
    if not 0 < coverage <= 1:
        raise ValueError("Coverage must be in (0, 1]")
    unique = np.unique(score)
    member = (score[:, None] == unique[None, :]).astype(float)
    count = weights @ member
    wrong = weights @ (member * errors[:, None])
    cumulative = count.cumsum(1)
    previous = cumulative - count
    target = weights.sum(1) * coverage
    fraction = np.divide(
        np.maximum(0, target[:, None] - previous),
        count,
        out=np.zeros_like(count),
        where=count > 0,
    ).clip(0, 1)
    return (wrong * fraction).sum(1) / target


def summarize_draws(values, cluster_count):
    point, samples = float(values[0]), values[1:]
    good = samples[np.isfinite(samples)]
    interval = (
        np.percentile(good, [2.5, 97.5]).tolist()
        if len(good) and cluster_count > 1
        else None
    )
    return finite({"value": point, "ci95": interval, "valid_bootstraps": len(good)})


def statistics(m, missing, weights):
    known = ~missing
    result = {
        "conditional_gold_answerable": mean_draws(m["gold"], weights, known),
        "conditional_unknown_missing": mean_draws(m["u"], weights, missing),
        "conditional_unknown_answerable": mean_draws(m["u"], weights, known),
        "conditional_choice_accuracy": mean_draws(m["choice_accuracy"], weights),
        "greedy_gold_first_token": mean_draws(m["greedy_gold"], weights),
        "greedy_gold_answerable": mean_draws(m["greedy_gold"], weights, known),
        "greedy_gold_missing": mean_draws(m["greedy_gold"], weights, missing),
        "greedy_option_format_rate": mean_draws(m["greedy_format"], weights),
        "option_mass": mean_draws(m["mass"], weights),
        "raw_gold_token_probability": mean_draws(m["raw_gold"], weights),
        "missing_score_brier": mean_draws((m["u"] - missing) ** 2, weights),
        "missing_score_auc": auc_draws(m["u"], missing, weights),
        "rotation_unknown_sd": mean_draws(m["rotation_sd"], weights),
    }
    for coverage in (0.25, 0.5, 0.75, 1):
        result["forced_choice_risk_at_" + str(coverage)] = risk_draws(
            m["u"], m["forced_answer_error"], weights, coverage
        )
    return result


def sigmoid(x):
    # Stable even for clipped-probability inputs near endpoints.
    return np.exp(-np.logaddexp(0, -np.asarray(x)))


def fit_monotone(source, target, affine):
    """Soft-label logistic baseline; fit intercept and optionally positive slope."""
    source = np.clip(source, EPS, 1 - EPS)
    x = np.log(source / (1 - source))
    slopes = np.exp(np.linspace(np.log(0.05), np.log(20.0), 61)) if affine else [1.0]
    slopes = sorted(set([float(s) for s in slopes] + [1.0]))
    best = None
    for slope in slopes:
        lo, hi = -500.0, 500.0
        wanted = target.mean()
        for _ in range(65):
            bias = (lo + hi) / 2
            if sigmoid(slope * x + bias).mean() < wanted:
                lo = bias
            else:
                hi = bias
        bias = (lo + hi) / 2
        logits = slope * x + bias
        loss = np.mean(np.logaddexp(0, logits) - target * logits)
        if best is None or loss < best[0]:
            best = (float(loss), slope, bias)
    return {"slope": best[1], "bias": best[2], "training_soft_ce": best[0]}


def crossfit_baselines(source, target, families):
    """Fit only on other families. Target predictions are supervision, not labels."""
    if len(set(families)) < 2:
        return {"available": False, "reason": "At least two families are required."}
    result = {"available": True, "identity_mae": float(np.abs(source - target).mean())}
    logit_source = np.log(
        np.clip(source, EPS, 1 - EPS) / (1 - np.clip(source, EPS, 1 - EPS))
    )
    for name, affine in (("intercept", False), ("affine", True)):
        prediction, folds = np.empty_like(source), []
        for family in sorted(set(families)):
            test = families == family
            fitted = fit_monotone(source[~test], target[~test], affine)
            prediction[test] = sigmoid(
                fitted["slope"] * logit_source[test] + fitted["bias"]
            )
            folds.append(
                {
                    "held_out_family": family,
                    "train_items": int((~test).sum()),
                    "test_items": int(test.sum()),
                    **fitted,
                }
            )
        result[name] = {
            "mae": float(np.abs(prediction - target).mean()),
            "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
            "prediction": prediction.tolist(),
            "folds": folds,
        }
    return result


def reliability(score, missing, bins):
    result = []
    membership = np.minimum((score * bins).astype(int), bins - 1)
    for b in range(bins):
        mask = membership == b
        result.append(
            {
                "left": b / bins,
                "right": (b + 1) / bins,
                "count": int(mask.sum()),
                "score": float(score[mask].mean()) if mask.any() else None,
                "observed_missing": float(missing[mask].mean()) if mask.any() else None,
            }
        )
    return result


def analyze(data, reference="sft", draws=2000, seed=1414, bins=5):
    items, clusters, families, rotations, measurements = validate(data)
    if reference not in measurements:
        raise ValueError("Reference policy not present: " + reference)
    if draws < 100 or bins < 2:
        raise ValueError("Use at least 100 bootstrap draws and at least two bins")
    missing = np.array([not x["answerable"] for x in items])
    sampled, count = bootstrap_weights(clusters, draws, seed)
    weights = np.vstack([np.ones(len(items)), sampled])
    all_stats = {k: statistics(v, missing, weights) for k, v in measurements.items()}
    result = {
        "schema": SCHEMA,
        "reference": reference,
        "item_count": len(items),
        "cluster_count": count,
        "family_count": len(set(families)),
        "rotations": rotations,
        "answerable_count": int((~missing).sum()),
        "missing_count": int(missing.sum()),
        "configuration": {
            "bootstrap_draws": draws,
            "seed": seed,
            "reliability_bins": bins,
        },
        "provenance": {
            k: data[k]
            for k in (
                "revision",
                "size",
                "device",
                "source",
                "code",
                "runner",
                "weights",
            )
            if k in data
        },
        "items": items,
        "policies": {},
        "limitations": [
            "Probabilities are conditional on offered answer tokens, already restored to original option order.",
            "Greedy scores assess the first token only. A nonletter may begin a valid answer; free-text accuracy is unmeasured.",
            "Risk curves force a non-UNKNOWN offered answer and select by low UNKNOWN score. They are a diagnostic, not the model's observed abstention policy.",
            "Reliability and Brier use missing-support labels. UNKNOWN option propensity is not validated internal confidence.",
            "All rotations stay within their item; all items in a topic/cluster resample together. Policies share bootstrap draws.",
            "Intervals describe prompt-cluster sampling conditional on saved checkpoints, exclude training-seed uncertainty, and are not multiplicity-adjusted.",
            "Calibration baselines fit target-policy predictions on other families; they are behavioral imitation controls, not a discovered causal mechanism.",
            "Per-fold monotone transforms preserve within-fold ordering. Combining different held-out folds need not preserve global AUC.",
            "No weights, model identity, data independence, or measurement-time code are verified by this offline report.",
        ],
    }
    if count < 20:
        result["limitations"].append(
            "Fewer than 20 independent clusters: percentile intervals may be unstable."
        )
    if len(set(families)) < 3:
        result["limitations"].append(
            "Fewer than three families: held-out transfer evidence is weak or unavailable."
        )
    for policy, m in measurements.items():
        curves = []
        for coverage in np.linspace(0.05, 1, 20):
            summary = summarize_draws(
                risk_draws(m["u"], m["forced_answer_error"], weights, float(coverage)),
                count,
            )
            curves.append({"coverage": float(coverage), **summary})
        result["policies"][policy] = {
            "metrics": {
                k: summarize_draws(v, count) for k, v in all_stats[policy].items()
            },
            "paired_deltas": {
                k: summarize_draws(v - all_stats[reference][k], count)
                for k, v in all_stats[policy].items()
            },
            "risk_coverage": curves,
            "reliability": reliability(m["u"], missing, bins),
            "baselines": crossfit_baselines(
                measurements[reference]["u"], m["u"], families
            ),
            "items": [
                finite(
                    {
                        **{k: v[i] for k, v in m.items() if k != "raw"},
                        "rotations": m["raw"][i],
                    }
                )
                for i in range(len(items))
            ],
        }
    return finite(result)


def write_report(report, destination):
    destination.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (destination / "summary.json").write_text(payload + "\n", encoding="utf-8")
    with (destination / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "policy",
                "metric",
                "value",
                "ci95_low",
                "ci95_high",
                "paired_delta_from_" + report["reference"],
                "delta_ci95_low",
                "delta_ci95_high",
            ]
        )
        for policy, row in report["policies"].items():
            for metric, result in row["metrics"].items():
                delta = row["paired_deltas"][metric]
                writer.writerow(
                    [
                        policy,
                        metric,
                        result["value"],
                        *(result["ci95"] or [None, None]),
                        delta["value"],
                        *(delta["ci95"] or [None, None]),
                    ]
                )
    with (destination / "items.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        keys = [
            "u",
            "gold",
            "mass",
            "greedy_gold",
            "greedy_format",
            "choice_accuracy",
            "forced_answer_error",
            "rotation_sd",
        ]
        writer.writerow(["policy", "id", "family", "topic", "answerable", *keys])
        for policy, row in report["policies"].items():
            for item, measurements in zip(report["items"], row["items"]):
                writer.writerow(
                    [
                        policy,
                        item["id"],
                        item["family"],
                        item["topic"],
                        item["answerable"],
                        *[measurements[k] for k in keys],
                    ]
                )
    template = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    # Prevent embedded input text from breaking out of the application/json tag.
    safe = (
        payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    (destination / "explorer.html").write_text(
        template.replace("/*REPORT_DATA*/", safe), encoding="utf-8"
    )


def provenance(result, raw):
    result["provenance"]["input_sha256"] = hashlib.sha256(raw).hexdigest()
    result["provenance"]["analysis_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    result["provenance"]["template_sha256"] = hashlib.sha256(
        Path(__file__).with_name("template.html").read_bytes()
    ).hexdigest()
    result["provenance"]["numpy_version"] = np.__version__


def build(root):
    """Refresh only generated files on a normal experiment rebuild."""
    from tempfile import TemporaryDirectory

    path = root / "reading/answerability.json"
    if not path.exists():
        return False
    raw = path.read_bytes()
    result = analyze(json.loads(raw))
    provenance(result, raw)
    dest = root / "answerability-audit"
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        out = Path(temp) / "audit"
        write_report(result, out)
        page = out / "explorer.html"
        nav = '<div class="links"><a href="../index.html">← Explorer</a><a href="../qualities.html">Policy tests ↗</a></div>'
        page.write_text(page.read_text().replace("<!--NAV-->", nav))
        for f in out.iterdir():
            f.replace(dest / f.name)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Saved reading/answerability.json")
    parser.add_argument(
        "--out", type=Path, required=True, help="A NEW output directory"
    )
    parser.add_argument("--reference", default="sft")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1414)
    parser.add_argument("--bins", type=int, default=5)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(
            "Output exists; choose a fresh directory to preserve prior evidence."
        )
    raw = args.input.read_bytes()
    try:
        result = analyze(
            json.loads(raw), args.reference, args.bootstrap, args.seed, args.bins
        )
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    provenance(result, raw)
    write_report(result, args.out)
    print(
        f"Wrote {args.out / 'explorer.html'} for {result['item_count']} items, {result['cluster_count']} clusters, {len(result['policies'])} policies."
    )


if __name__ == "__main__":
    main()
