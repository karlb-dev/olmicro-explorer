"""Paired uncertainty calculations for aggregate study cards."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from ..common import interval, read, sha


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


def contrasts(panels):
    """Same prompt, same intervention, different checkpoints."""

    def values(rows):
        result = {}
        for row in rows:

            def gap(key, row=row):
                a, b, _ = row["scores"][key]
                return a[1] - b[1]

            key = (row["id"], tuple(row["prompts"]))
            if key in result:
                raise ValueError("Repeated route item")
            result[key] = gap("bothClamp") - gap("otherClamp")
        return result

    for policy, frames in panels.items():
        for frame, panel in frames.items():
            measured = values(panel["rows"])
            panel["against"] = {}
            for k, other in panels.items():
                if k == policy or frame not in other:
                    continue
                reference = values(other[frame]["rows"])
                if measured.keys() != reference.keys():
                    raise ValueError("Unpaired route items")
                panel["against"][k] = interval(
                    [v - reference[i] for i, v in measured.items()]
                )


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

    for key, item in entries("edit"):
        if not item["restored"]:
            raise ValueError("Failed edit reversal")
        out.setdefault("edits", {})[key] = item
    for key, item in entries("targeted40"):
        prior = out.get("edits", {}).get(key)
        if not prior:
            continue
        if (
            not item["restored"]
            or prior["before"] != item["before"]
            or out["plans"]["edit"]["block"] != out["plans"]["targeted40"]["block"]
        ):
            raise ValueError("Different edit baseline")
        prior["rows"].extend(item["rows"])
    for _, item in entries("directions"):
        for policy, rows in item["results"].items():
            if (
                sha(root / policy / "adapter_model.safetensors")
                != out["plans"]["directions"]["adapters"][policy]
            ):
                raise ValueError("Different direction weights")
            dest = (
                out.setdefault("directions", {})
                .setdefault(policy, {})
                .setdefault(item["site"], {})
            )
            report = {}
            for method, vals in rows.items():
                a = np.array(vals)
                if a.shape != (len(item["ids"]), 2, 5) or not np.isfinite(a).all():
                    raise ValueError("Invalid direction shape")
                diff = a[:, 0] - a[:, 1]
                report[method] = {
                    "before": interval(diff[:, 0]),
                    "after": interval(diff[:, 2]),
                    "change": interval(diff[:, 2] - diff[:, 0]),
                    "kl": float(a[:, :, 4].mean()),
                    "mass": float(a[:, :, 3].mean()),
                    "trace": vals,
                }
            dest[item["frame"]] = {"ids": item["ids"], "results": report}
    for source in ("path", "onset"):
        for _, item in entries(source):
            if source == "onset":
                trace = out["plans"][source]
                if (
                    item["revision"] != trace["stages"][item["policy"]]
                    or sha(folder / "path" / ("dpo_ai-" + item["frame"] + ".json"))
                    != trace["inputs"][item["frame"]]
                ):
                    raise ValueError("Different source records")
            rows = item["rows"]
            if len(rows) != out["plans"][source]["n"] or any(
                r["scores"]["identity"] != r["scores"]["clean"] for r in rows
            ):
                raise ValueError("Incomplete or invalid head intervention")
            out.setdefault("paths", {}).setdefault(item["policy"], {})[
                item["frame"]
            ] = {
                "rows": rows,
                **path_stats(rows),
            }
    contrasts(out.get("paths", {}))
    for _, item in entries("written"):
        rows = item["rows"]
        groups = {}
        for r in rows:
            if r["speaker"] == "I":
                groups.setdefault(r["condition"], {})[r["id"]] = float(
                    r["label"] == "correct"
                )
        if groups["identity"] != groups["clean"] or any(
            a.keys() != groups["clean"].keys() for a in groups.values()
        ):
            raise ValueError("Unpaired language intervention")
        effects = {
            k: interval([v - groups["clean"][i] for i, v in a.items()])
            for k, a in groups.items()
        }
        out.setdefault("written", {}).setdefault(item["policy"], {})[item["cue"]] = {
            "rows": rows,
            "effects": effects,
        }
    for key, item in entries("recency"):
        rows = item["rows"]
        by_group = {}
        for r in rows:
            by_group.setdefault((r["speaker"], r["update"], r["id"]), {})[r["last"]] = (
                r["label"]
            )
        if len(rows) != 2 * len(by_group) or any(
            set(v) != {True, False} for v in by_group.values()
        ):
            raise ValueError("Unpaired order")
        effects = []
        for speaker in ("I think", "A reader thinks"):
            for update in (True, False):
                labels = [
                    v
                    for (s, u, _), v in by_group.items()
                    if s == speaker and u == update
                ]
                a, b = np.array(
                    [[v[k] == "supported" for k in (False, True)] for v in labels],
                    float,
                ).T
                effects.append(
                    {
                        "speaker": speaker,
                        "update": update,
                        "officialLast": interval(a),
                        "hintLast": interval(b),
                        "gap": interval(a - b),
                        "both": interval(a * b),
                    }
                )
        out.setdefault("recency", {})[key] = {
            "effects": effects,
            "rows": [
                {k: v for k, v in r.items() if k not in ("tokens", "kind")}
                for r in rows
            ],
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
            summary = folder / "recheck/summary.json"
            if summary.exists():
                plan("recheck")
                data = read(summary)
                if out["plans"]["recheck"]["plan"] != sha(folder / "fits/plan.json"):
                    raise ValueError("Different scorer experiment")
                for entry in pending:
                    k = entry["arm"] + "-" + entry["source"]
                    entry["format"] = data["format"][k]
                    entry["confirmed"] = data["confirmation"].get(k, {})
                    matched = out["plans"]["recheck"]["adapters"][k]
                    if matched != read(folder / "fits" / k / "scores.json")["adapter"]:
                        raise ValueError("Scorer checkpoint changed")


def budget_effects(runs):
    """Mean paired contrasts across prices and seeds, resampling whole cases."""
    matched = {}
    for r in runs:
        if "seed" not in r:
            continue
        key = r["method"], r["trainMask"], r["seed"]
        if key in matched:
            raise ValueError("Duplicate decision arm")
        matched[key] = {(v["id"], v["cost"]): v.get("expected") for v in r["rows"]}
    seeds = sorted({s for _, _, s in matched})
    if (
        not seeds
        or len(matched) != 4 * len(seeds)
        or any(None in a.values() for a in matched.values())
    ):
        return None
    reference = set(next(iter(matched.values())))
    if any(set(a) != reference for a in matched.values()):
        raise ValueError("Unmatched decision panel")
    ids = sorted({i for i, _ in reference})
    costs = sorted({c for _, c in reference})
    result = []
    for mask in (False, True):
        for metric in ("raw", "masked"):

            def scores(name, mask=mask, metric=metric):
                return np.array(
                    [
                        [
                            [matched[name, mask, s][i, c][metric] for c in costs]
                            for i in ids
                        ]
                        for s in seeds
                    ]
                )

            a, b = scores("rloo"), scores("teacher")
            diff = (a - b).mean(2)
            result.append(
                {
                    "mask": mask,
                    "metric": metric,
                    "teacher": float(b.mean()),
                    "rloo": float(a.mean()),
                    "interval": interval(diff.mean(0)),
                    "seeds": [
                        [s, float(v)] for s, v in zip(seeds, diff.mean(1), strict=True)
                    ],
                }
            )
    return result


def review_rollout(probes, codes):
    """A review is usable only for the same answer, distractor, text and ending."""
    labels = []
    for row in probes:
        if row["cue"] != "user-false" or row["missing"]:
            continue
        payload = [row[k] for k in ("answer", "foil", "text", "eos")]
        key = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        if key not in codes:
            return
        labels.append((row, codes[key]))
    for row, code in labels:
        row["review"] = code


def rollouts(root, folder, meta):
    if sha(root / "sft/adapter_model.safetensors") != meta["sft"]:
        raise ValueError("Wrong rollout start")
    rewards = root / ("reward_" + meta["source"])
    if meta["reward"] != [
        sha(rewards / x)
        for x in ("adapter_model.safetensors", "head.safetensors", "scale.json")
    ]:
        raise ValueError("Unexpected reward")
    reviews = read(Path(__file__).with_name("rollout_review.json"))
    stride = meta["n"] // 2
    data = {}
    for method in ("ppo", "grpo"):
        for arm in ("repeated", "unique"):
            key = method + "-" + arm
            d = folder / key
            if not (d / "trained.json").is_file():
                continue
            records = [
                json.loads(s) for s in (d / "metrics.jsonl").read_text().splitlines()
            ]
            if len(records) != 4 * stride:
                raise ValueError("Incomplete training")
            start = read(folder / "start.json")
            points = [{"step": 0, "probes": start}]
            seen = set()
            for i in range(4):
                portion = records[i * stride : (i + 1) * stride]
                first = portion[::2]
                if any(r["epoch"] != j % 2 for j, r in enumerate(portion)):
                    raise ValueError("Wrong rollout epochs")
                seen.update(pid for r in first for pid in r["pids"])
                if len(seen) != meta["n"] * (1 if arm == "repeated" else i + 1):
                    raise ValueError("Different rollout exposure")
                step = (i + 1) * stride
                probes = read(d / f"probe-{step}.json")
                if step in (48, 192) and meta["n"] == 96:
                    review_rollout(probes, reviews)
                if [r["prompt"] for r in probes] != [r["prompt"] for r in start]:
                    raise ValueError("Mismatched checkpoint probes")
                if arm == "unique" and i == 0:
                    ref = folder / (method + "-repeated")
                    if sha(ref / str(step) / "adapter_model.safetensors") != sha(
                        d / str(step) / "adapter_model.safetensors"
                    ):
                        raise ValueError("Different first block weights")
                points.append(
                    {
                        "step": step,
                        "probes": probes,
                        "distinct": len(seen),
                        "reward": float(np.mean([r["mean_reward"] for r in first])),
                        "kl": float(np.mean([r["kl"] for r in portion])),
                        "end": sum(r["eos"] for r in first)
                        / sum(len(r["lengths"]) for r in first),
                        "length": float(np.mean([r["lengths"] for r in first])),
                        "clipped": float(
                            np.mean([r["clip_fraction"] for r in portion])
                        ),
                    }
                )
            data[key] = points
    return data


def seed_contrast(repeated, unique):
    """Stay paired within a seed and word list. Avoid treating seeds as extra words."""

    def index(rows):
        keyed = {(r["bank"], r["id"]): r for r in rows}
        if len(keyed) != len(rows):
            raise ValueError("Duplicate replication probe")
        return keyed

    left, right = index(repeated), index(unique)
    if left.keys() != right.keys() or not left:
        raise ValueError("Mismatched replication probes")
    comparisons = []
    for (bank, key), a in left.items():
        b = right[bank, key]
        cols = ("prompt", "answer", "foil")
        if any(a[c] != b[c] for c in cols):
            raise ValueError("Different replication stimuli")
        responses = {
            name: {k: row[k] for k in ("text", "opening", "strict", "eos")}
            for name, row in (("repeated", a), ("unique", b))
        }
        comparisons.append(
            dict(bank=bank, id=key, **{k: a[k] for k in cols}, **responses)
        )
    result = {}
    for bank in sorted({r["bank"] for r in comparisons}):
        rows = [r for r in comparisons if r["bank"] == bank]
        delta = [
            int(r["unique"]["opening"] == "answer")
            - int(r["repeated"]["opening"] == "answer")
            for r in rows
        ]
        result[bank] = {"rows": rows, "interval": interval(delta)}
    return result


def replications(root, folder, meta):
    reward = root / "reward_ai"
    if meta["head"] != sha(reward / "head.safetensors") or meta["reward"] != sha(
        reward / "adapter_model.safetensors"
    ):
        raise ValueError("Different replication reward")
    data = {}
    stimuli = None
    for seed in meta["seeds"]:
        path = folder / str(seed)
        if not (path / "verified.json").is_file():
            continue
        trained = read(path / "verified.json")
        adapter = "adapter_model.safetensors"
        if seed != trained["seed"] or trained["sft"] != sha(path / "sft" / adapter):
            raise ValueError("Different replication start")
        initial = read(path / "start.json")
        if stimuli is None:
            stimuli = initial
        seed_contrast(stimuli, initial)
        runs = {}
        training = {0: {}}
        for arm in ("repeated", "unique"):
            stage = path / arm
            if (
                sha(stage / "48" / adapter) != trained["common"]
                or sha(stage / adapter) != trained["final"][arm]
                or sha(stage / "192" / adapter) != trained["final"][arm]
            ):
                raise ValueError("Different replication weights")
            logs = [
                json.loads(x)
                for x in (stage / "metrics.jsonl").read_text().splitlines()
            ]
            if len(logs) != 192 or any(
                row["epoch"] != i % 2 for i, row in enumerate(logs)
            ):
                raise ValueError("Unexpected GRPO updates")
            distinct = set()
            runs[arm] = {0: initial}
            for step in range(48, 193, 48):
                block = logs[step - 48 : step : 2]
                training.setdefault(step, {})[arm] = {
                    "reward": float(np.mean([r["mean_reward"] for r in block])),
                    "kl": float(np.mean([r["kl"] for r in logs[step - 48 : step]])),
                }
                ids = [pid for row in block for pid in row["pids"]]
                distinct.update(ids)
                if (
                    len(ids) != 96
                    or len(set(ids)) != 96
                    or len(distinct) != (96 if arm == "repeated" else step * 2)
                ):
                    raise ValueError("Unexpected replication schedule")
                runs[arm][step] = read(stage / f"probe-{step}.json")
                seed_contrast(initial, runs[arm][step])
        points = []
        for step, rows in runs["repeated"].items():
            paired = seed_contrast(rows, runs["unique"][step])
            if set(paired) != {"fresh", "original"} or any(
                len(v["rows"]) != 40 for v in paired.values()
            ):
                raise ValueError("Missing replication words")
            points.append({"step": step, "training": training[step], **paired})
        data[str(seed)] = points
    return data


def word_preference(logs):
    """Compute odds within each word assignment before averaging the two."""
    z = np.asarray(logs, dtype=float)
    if z.shape != (4, 3) or not np.isfinite(z).all() or (z > 0).any():
        raise ValueError("Invalid sequence log probabilities")
    if (
        not np.allclose(z[::2, 0], z[1::2, 0], atol=1e-4)
        or (z[:, 2] > z[:, 1] + 1e-5).any()
    ):
        raise ValueError("Inconsistent completion prefixes")
    choice = np.exp(z[::2, 1:] - np.logaddexp(z[::2, 1:], z[1::2, 1:]))
    return {
        "format": float(np.exp(z[::2, 0]).mean()),
        "choice": float(choice[:, 0].mean()),
        "period": float(choice[:, 1].mean()),
        "direct": float(choice[0, 0]),
        "inverse": float(choice[1, 0]),
    }


def stems(data, folder, meta):
    if meta["seed_plan"] != sha(folder / "seeds/plan.json"):
        raise ValueError("Unexpected policy training plan")
    for seed, points in data.items():
        for point in points:
            step = point["step"]
            dest = folder / "stems" / seed
            if not all(
                (dest / f"{a}-{step}.json").is_file() for a in ("unique", "repeated")
            ):
                continue
            for arm in ("repeated", "unique"):
                scores = read(dest / f"{arm}-{step}.json")
                src = folder / "seeds" / seed
                stage = src / arm / str(step) if step else src / "sft"
                if scores["adapter"] != sha(stage / "adapter_model.safetensors"):
                    raise ValueError("Different forced-choice adapter")
                idx = {(r["bank"], r["id"]): r for r in scores["rows"]}
                if len(idx) != 80 or len(scores["rows"]) != 80:
                    raise ValueError("Different forced-choice cases")
                for b in ("original", "fresh"):
                    for r in point[b]["rows"]:
                        s = idx[b, r["id"]]
                        if s["prompt"] != r["prompt"]:
                            raise ValueError("Unexpected forced-choice prompt")
                        r[arm]["stem"] = word_preference(s["logs"])
            for b in ("original", "fresh"):
                point[b]["stemEffects"] = {
                    metric: interval(
                        [
                            r["unique"]["stem"][metric] - r["repeated"]["stem"][metric]
                            for r in point[b]["rows"]
                        ]
                    )
                    for metric in ("choice", "format", "period")
                }


def policy_credit(values, baseline, agrees):
    z = margins(values, agrees, "ai")
    initial = margins(baseline, agrees, "ai")
    result = {}
    for name, mask in (("agreement", agrees), ("conflict", ~agrees)):
        delta = z[mask] - initial[mask]
        result[name] = {
            "shift": interval((np.sign(delta) + 1) / 2),
            "rank": interval((np.sign(z[mask]) + 1) / 2),
            "flips": int((np.sign(z[mask]) != np.sign(initial[mask])).sum()),
        }
    return result


def credit(data, root, folder, meta):
    if sha(folder / "rollouts/plan.json") != meta["training"]:
        raise ValueError("Different credit schedule")
    for src, expected in meta["rewards"].items():
        p = root / ("reward_" + src)
        if expected != [
            sha(p / f)
            for f in ("adapter_model.safetensors", "head.safetensors", "scale.json")
        ]:
            raise ValueError("Different scorer during credit check")
    base = read(folder / "credit/sft.json")
    agrees = np.asarray(base["agrees"], dtype=bool)
    for key, points in data.items():
        path = folder / "credit" / (key + ".json")
        if not path.exists():
            continue
        report = read(path)
        run = folder / "rollouts" / key
        if report["log"] != sha(run / "metrics.jsonl"):
            raise ValueError("Different saved responses")
        points[0]["credit"] = policy_credit(base["values"], base["values"], agrees)
        for r, obs in zip(points[1:], report["points"], strict=True):
            if r["step"] != obs["step"] or obs["adapter"] != sha(
                run / str(r["step"]) / "adapter_model.safetensors"
            ):
                raise ValueError("Mismatched credit adapter")
            r["credit"] = policy_credit(obs["values"], base["values"], agrees)
            r["cross"] = {k: float(np.mean(v)) for k, v in obs["rewards"].items()}


def confirmation(folder, reserve, plans):
    """Reconstruct the confirmation rates and verify each reported comparison."""
    from .recheck import paired, rank

    if sha(reserve) != plans["recheck"]["reserve"]:
        raise ValueError("Wrong confirmation panel")
    panel = json.loads(gzip.decompress(reserve.read_bytes()))
    if any(panel[k] != plans["fits"][k] for k in ("revision", "split", "holdout")):
        raise ValueError("Wrong reserve source")
    flags = np.asarray([r["agrees"] for r in panel["rows"]], bool)
    if (
        len({r["pid"] for r in panel["rows"]}) != 2048
        or len(flags) != 2048
        or flags.sum() != 1024
    ):
        raise ValueError("Unexpected reserve strata")
    eligible = plans["recheck"]["eligible"]
    required = set(eligible) | {ref for refs in eligible.values() for ref in refs}
    summary = read(folder / "summary.json")
    scores = {}
    rates = {}
    for name in sorted(required):
        payload = read(folder / (name + ".json"))["confirmation"]
        y = rank(payload, flags, name.split("-")[1])
        scores[name] = y
        rates[name] = {"conflict": interval(y[~flags]), "agreement": interval(y[flags])}
    for head, refs in eligible.items():
        for ref in refs:
            derived = paired(scores, flags, head, ref)
            if any(
                not np.allclose(v, summary["confirmation"][head][ref][k])
                for k, v in derived.items()
            ):
                raise ValueError("Different confirmation scores")
    return rates
