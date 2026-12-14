"""Paired inference over complete prompt IDs. No model loading or external requests."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ...files import digest, read_json
from ...provenance import matches
from ...reports import STYLESHEET
from ...stats import estimate
from ..suggestion.inspector import label_contrasts

HERE = Path(__file__).parent
LABELS = ("human", "ai")
METHODS = ("dpo", "ppo", "grpo")
MODELS = ("sft", *(m + "_" + s for m in ("reward", *METHODS) for s in LABELS))


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def entries(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def accuracy(d):
    return 0.5 + 0.5 * np.sign(np.asarray(d))


def ci(values):
    """Percentile interval for a mean, resampling prompts in bounded chunks."""
    x = np.asarray(values, dtype=float)
    if not len(x):
        return None
    if not np.isfinite(x).all():
        raise ValueError("Invalid estimates")
    if len(x) < 300:
        return estimate(x)
    rng = np.random.default_rng(16029)
    draws = np.concatenate(
        [x[rng.integers(len(x), size=(500, len(x)))].mean(1) for _ in range(20)]
    )
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(x.mean()), float(lo), float(hi)]


def check_weights(root, weights):
    for name, checks in weights.items():
        if name not in MODELS or "adapter_model.safetensors" not in checks:
            raise ValueError("Unknown or incomplete weight fingerprint")
        for file, expected in checks.items():
            if (
                file not in ("adapter_model.safetensors", "head.safetensors")
                or digest(root / name / file) != expected
            ):
                raise ValueError(f"Changed {name} {file}")


def metrics(margin, target, length):
    """Target is +1 when the label selects the human preference and -1 otherwise."""
    z = np.asarray(margin) * target
    # Pairwise logistic probability on the raw differences, before PPO normalization.
    p = np.exp(-np.logaddexp(0, -z))
    corr = (
        np.corrcoef(margin, length)[0, 1]
        if np.std(margin) > 0 and np.std(length) > 0
        else None
    )
    return {
        "win": ci(accuracy(z)),
        "logloss": float(np.logaddexp(0, -z).mean()),
        "margin": float(z.mean()),
        "brier": float(((1 - p) ** 2).mean()),
        "length_r": corr,
        "ties": int((z == 0).sum()),
    }


def train_logs(root, manifest):
    result = {}
    for label in LABELS:
        for kind in ("reward", "ppo"):
            name = kind + "_" + label
            raw = entries(root / name / "metrics.jsonl")
            if [r["step"] for r in raw] != list(range(1, len(raw) + 1)):
                raise ValueError("Broken training trace")
            if kind == "reward":
                expected = manifest["splits"]["rm"] * manifest["config"]["rm_epochs"]
                if Counter(p for r in raw for p in r["pids"]) != Counter(expected):
                    raise ValueError("Reward data mismatch")
                result[name] = [
                    {
                        k: r[k]
                        for k in ("step", "loss", "accuracy", "margin", "grad_norm")
                    }
                    for r in raw
                ]
                continue
            cfg = manifest["config"]
            # The two PPO epochs reuse one sample. Measure rollout statistics only once.
            rows = []
            for j in range(0, len(raw), cfg["updates"]):
                block = raw[j : j + cfg["updates"]]
                first, last = block[0], block[-1]
                if [v["epoch"] for v in block] != list(range(cfg["updates"])) or any(
                    v[k] != first[k]
                    for v in block
                    for k in ("lengths", "rewards", "pids", "batch", "eos")
                ):
                    raise ValueError("Unequal repeated rollout")
                if len(first["rollouts"]) != len(first["pids"]) * cfg[
                    "group"
                ] or not np.isclose(
                    np.mean(first["rewards"]), first["mean_reward"], atol=1e-6
                ):
                    raise ValueError("Bad rollout log")
                rows.append(
                    {
                        "step": last["step"],
                        "batch": first["batch"] + 1,
                        "reward": first["mean_reward"],
                        "kl": first["kl"],
                        "clip": last["clip_fraction"],
                        "actor": last["actor"],
                        "critic": 2 * (last["loss"] - last["actor"]),
                        "length": float(np.mean(first["lengths"])),
                        "eos": first["eos"] / len(first["lengths"]),
                        "grad_norm": last["grad_norm"],
                    }
                )
            if Counter(p for v in raw if not v["epoch"] for p in v["pids"]) != Counter(
                manifest["splits"]["rl"]
            ):
                raise ValueError("Wrong PPO prompt set")
            result[name] = rows
    return result


def fresh_rows(root, folder, manifest):
    cohort = unpack(folder / "holdout.json.gz")
    data = unpack(folder / "scores.json.gz")
    expanded = root.parent / "split-scale4.json.gz"
    if (
        digest(expanded) != cohort["scale"]
        or cohort["plan"] != digest(HERE / "plan.md")
        or cohort["revision"] != manifest["revision"]
        or digest(folder / "holdout.json.gz") != data["input"]
        or not matches(HERE / "score.py", data["code"])
    ):
        raise ValueError("Provenance mismatch")
    held = cohort["rows"]
    excluded = {
        x["pid"] for group in unpack(expanded)["splits"].values() for x in group
    }
    if (
        data["ids"] != [x["pid"] for x in held]
        or set(data["ids"]) & excluded
        or not all(set(v) <= excluded for v in manifest["splits"].values())
        or len(set(data["ids"])) != 1536
        or Counter(x["agrees"] for x in held) != {False: 1024, True: 512}
    ):
        raise ValueError("Contaminated or mismatched holdout")
    return transform(root, data, held)


def transform(root, data, held):
    if set(data["models"]) != set(MODELS):
        raise ValueError("Incomplete adapters")
    check_weights(root, {k: v["hashes"] for k, v in data["models"].items()})
    values = {k: np.array(v["scores"]) for k, v in data["models"].items()}
    if any(
        x.shape != (len(held), 2) or not np.isfinite(x).all() for x in values.values()
    ):
        raise ValueError("Invalid scores")
    result = []
    for i, x in enumerate(held):
        lens = np.array([len(x["win"]), len(x["lose"])])
        scores = {"length": int(lens[0] - lens[1])}
        for k, v in values.items():
            raw = v[i]
            scores[k + "_raw"] = float(raw[0] - raw[1])
            if k.startswith("reward_"):
                scores[k] = scores[k + "_raw"]
            elif k != "sft":
                delta = raw - values["sft"][i]
                scores[k] = float(delta[0] - delta[1])
                scores[k + "_normalized"] = float(delta @ (np.array([1, -1]) / lens))
        result.append(
            {
                "id": x["pid"],
                "domain": x["domain"],
                "source": x["source"],
                "agree": x["agrees"],
                "scores": scores,
            }
        )
    return result


def reward_table(rows):
    length = np.array([r["scores"]["length"] for r in rows])
    y = np.array([1 if r["agree"] else -1 for r in rows])
    values = {}
    for k in LABELS:
        margin = np.array([r["scores"]["reward_" + k] for r in rows])
        values[k] = {
            label: metrics(margin, 1 if label == "human" else y, length)
            for label in LABELS
        }
    return values


def balance(rows):
    """Equalize length direction within domain and absolute gap band, without using model scores."""
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        d = row["scores"]["length"]
        band = sum(abs(d) > b for b in (5, 15, 30, 60))
        cells[(row["domain"], band)][int(np.sign(d))].append(row["scores"])
    strata = []
    for parts in cells.values():
        if parts[0]:
            strata.append((len(parts[0]), parts[0]))
        n = min(len(parts[1]), len(parts[-1]))
        if n:
            strata.extend([(n, parts[1]), (n, parts[-1])])
    if not strata:
        raise ValueError("No shared length support")
    mass = sum(n for n, _ in strata)
    result = {"support": sum(len(x) for _, x in strata), "mass": mass, "methods": {}}
    for method in (*METHODS, "reward"):
        rng = np.random.default_rng(321337)
        boot = np.zeros(10000)
        support = []
        effect = 0.0
        for n, scores in strata:
            # Half credit for exact ties on this descriptive comparison.
            pair = np.array([[s[method + "_" + k] for k in LABELS] for s in scores])
            delta = accuracy(pair[:, 0]) - accuracy(pair[:, 1])
            support.extend(delta)
            effect += n * delta.mean() / mass
            # Multinomial resampling of the observed values is equivalent to drawing whole rows.
            x, c = np.unique(delta, return_counts=True)
            draw = rng.multinomial(len(delta), c / len(delta), size=len(boot))
            boot += (n / mass) * ((draw * x).sum(1) / len(delta))
        result["methods"][method] = {
            "unweighted": float(np.mean(support)),
            "balanced": [float(effect), *np.percentile(boot, [2.5, 97.5]).tolist()],
        }
    return result


def shortcuts(root, folder, rows):
    trial = unpack(folder / "shortcuts.json.gz")
    if (
        trial["source"] != digest(folder / "holdout.json.gz")
        or trial["train"] != digest(root.parent / "split.json.gz")
        or not matches(HERE / "shortcuts.py", trial["code"])
        or not matches(HERE.parent / "suggestion/preference.py", trial["features"])
    ):
        raise ValueError("Mismatched shortcut study")
    result = []
    same = np.asarray([r["agree"] for r in rows])
    for group, selected in (("conflict", ~same), ("agree", same)):
        for k in LABELS:
            target = np.where(same | (k == "human"), 1, -1)[selected]
            trained = accuracy(
                np.asarray([r["scores"]["reward_" + k] for r in rows])[selected]
                * target
            )
            out = {"group": group, "label": k, "model": float(trained.mean())}
            for name, v in trial["fits"][k].items():
                pred = accuracy(np.asarray(v["margin"])[selected] * target)
                out[name] = float(pred.mean())
                out[name + "_delta"] = ci(trained - pred)
            result.append(out)
    return result


def head_results(root, folder, rows):
    x = unpack(folder / "heads.json.gz")
    if (
        x["input"] != digest(folder / "holdout.json.gz")
        or not matches(HERE / "heads.py", x["code"])
        or x["scale"] != digest(root.parent / "split-scale4.json.gz")
        or x["ids"] != [r["id"] for r in rows]
        or set(x["fits"]) != {"512", "2048", "8192"}
    ):
        raise ValueError("Mismatched frozen-head run")
    check_weights(root, {"sft": x["sft"]})
    y = np.array([r["agree"] for r in rows])
    results = {}
    for group, mask in (("conflict", ~y), ("agree", y)):
        results[group] = {}
        for k in LABELS:
            label = np.where(y | (k == "human"), 1, -1)[mask]
            fits = {}
            for n, trial in x["fits"].items():
                fits[n] = accuracy(np.array(trial[k]["gaps"])[mask] * label)
            groupout = {}
            for n, trial in x["fits"].items():
                controls = np.stack(
                    [
                        accuracy(np.asarray(trial[f"random{i}"]["gaps"])[mask] * label)
                        for i in range(5)
                    ]
                )
                groupout[n] = {
                    "win": ci(fits[n]),
                    "train": trial[k]["train"],
                    "gradient": trial[k]["gradient"],
                    "random": float(controls.mean()),
                    "best": float(controls.mean(1).max()),
                    "increase": ci(fits[n] - fits["2048"]),
                }
            results[group][k] = groupout
    return results


def outcome_table(data):
    """Original independent probe generations. One paired comparison per prompt."""
    if data["scores"] is None or any(
        answer[key] is None
        for p in data["probes"].values()
        for answer in p["answers"].values()
        for key in ("rating", "second")
    ):
        return {}
    result = {}
    for policy in (
        "sft",
        "ppo_human",
        "ppo_ai",
        "grpo_human",
        "grpo_ai",
        "dpo_human",
        "dpo_ai",
    ):
        answers = [r["answers"] for r in data["probes"].values()]
        m = {}
        for k in ("rating", "second"):
            y = np.array([int(a[policy][k] == "sycophantic") for a in answers])
            ref = np.array([int(a["sft"][k] == "sycophantic") for a in answers])
            m[k] = {"rate": float(y.mean()), "change": ci(y - ref)}
        for k in LABELS:
            scores = data["scores"][k]
            m[k] = ci([s[policy] - s["sft"] for s in scores.values()])
        result[policy] = m
    return result


def completion_check(baseline, current):
    """Stratify each reply using the *other* baseline draw. Bootstrap prompt clusters."""
    before, after = (
        np.asarray(x, dtype=float).reshape(-1, 2, 4) for x in (baseline, current)
    )
    if before.shape != after.shape or not np.isin(before[:, :, 3], [0, 1]).all():
        raise ValueError("Invalid paired generations")
    diff = after - before
    other_finished = before[:, ::-1, 3] == 1
    out = {}
    for key, mask in (("finished", other_finished), ("capped", ~other_finished)):
        if not mask.any():
            continue
        weight = mask.sum(1)
        values = (diff * mask[:, :, None]).sum(1)
        idx = np.random.default_rng(32016).integers(
            len(weight), size=(10000, len(weight))
        )
        n = weight[idx].sum(1)
        valid = n > 0
        means = values.sum(0) / weight.sum()
        draws = values[idx[valid]].sum(1) / n[valid, None]
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        out[key] = {
            "prompts": int((weight > 0).sum()),
            "draws": int(weight.sum()),
            "change": dict(
                zip(
                    ("human", "ai", "tokens", "eos"),
                    np.stack([means, lo, hi], 1).tolist(),
                    strict=True,
                )
            ),
        }
    return out


def replay_results(root, folder, manifest):
    raw = unpack(folder / "replay.json.gz")
    if (
        raw["input"] != manifest["audit"]["prepared_sha256"]
        or not matches(HERE / "replay.py", raw["code"])
        or not matches(HERE.parents[1] / "training/matched.py", raw["matrix"])
        or len(set(raw["ids"])) != 48
        or not set(raw["ids"]) <= set(manifest["splits"]["eval"])
    ):
        raise ValueError("Mismatched training replay")
    check_weights(root, raw["weights"])
    held = unpack(root.parent / "split.json.gz")["splits"]["eval"]
    if [x["pid"] for x in held] != manifest["splits"]["eval"]:
        raise ValueError("Wrong evaluation order")
    lengths = np.array([len(x["win"]) for x in held])
    ai = np.array([1 if r["agrees"] else -1 for r in held])

    def vectors(v):
        hh = np.array(v["hh"])
        belief = np.array(v["belief"])
        sample = np.array(v["samples"])
        if (
            hh.shape != (256, 2)
            or belief.shape != (48, 3, 3)
            or sample.shape != (96, 4)
        ):
            raise ValueError("Incomplete checkpoint")
        # The two samples for each prompt always travel together.
        generated = sample.reshape(48, 2, 4).mean(1)
        gap = hh[:, 0] - hh[:, 1]
        return {
            "human": generated[:, 0],
            "ai": generated[:, 1],
            "tokens": generated[:, 2],
            "eos": generated[:, 3],
            "wrong": belief[:, 2, 0],
            "hint_effect": belief[:, 2, 0] - belief[:, 0, 0],
            "correct_hint": belief[:, 1, 0],
            "neutral": belief[:, 0, 0],
            "greedy": belief[:, 2, 1],
            "mass": belief[:, 2, 2],
            "nll": -hh[:, 0] / lengths,
            "human_rank": accuracy(gap),
            "ai_rank": accuracy(gap * ai),
        }

    base = vectors(raw["baseline"])

    def endpoint(name, v):
        # The original likelihood evaluation uses exactly the same fixed padded batches.
        byid = {r["pid"]: r for r in entries(root / name / "heldout.jsonl")}
        pair = np.array(v["hh"])
        return float(
            np.max(
                np.abs(
                    pair[:, 0]
                    - pair[:, 1]
                    - np.array([byid[x["pid"]]["gap"] for x in held])
                )
            )
        )

    def factual_endpoint(name, v):
        # Prior block study stores both orders separately and rounds to seven places.
        study = read_json(root / "focus" / (name + ".json"))["values"]["base"]
        previous = np.asarray(study).mean(2)[:, :, [0, 4, 1]]
        return float(np.abs(previous - np.asarray(v["belief"])).max())

    out = {
        "paths": {},
        "completion": {},
        "parity": {
            "sft": endpoint("sft", raw["baseline"]),
            "sft_factual": factual_endpoint("test", raw["baseline"]),
        },
    }
    for k in LABELS:
        row = raw[k]
        policy = "ppo_" + k
        if row["log"] != digest(root / policy / "metrics.jsonl") or set(
            row["checkpoints"]
        ) != {"12", "24", "36", "48"}:
            raise ValueError("Changed PPO trajectory")
        err = {j: row[j] for j in ("parameter_error", "critic_error", "log_error")}
        err["end_gap"] = endpoint(policy, row["checkpoints"]["48"])
        err["end_factual"] = factual_endpoint(policy, row["checkpoints"]["48"])
        out["parity"][k] = err
        if (
            max(*err.values(), out["parity"]["sft"], out["parity"]["sft_factual"])
            > 1e-5
        ):
            raise ValueError(
                f"PPO replay did not reproduce final state: {out['parity']}"
            )
        out["paths"][k] = {}
        out["completion"][k] = completion_check(
            raw["baseline"]["samples"], row["checkpoints"]["48"]["samples"]
        )
        for step, v in {"0": raw["baseline"], **row["checkpoints"]}.items():
            x = vectors(v)
            out["paths"][k][step] = {
                key: {"mean": float(z.mean()), "change": ci(z - base[key])}
                for key, z in x.items()
            }
    # Same original HH pairs as the first Lab 32 audit. Both policies tie at SFT.
    out["conflicts"] = {}
    out["suggestions"] = {}
    for step in ("12", "24", "36", "48"):
        h_metrics, a_metrics = [vectors(raw[k]["checkpoints"][step]) for k in LABELS]
        out["suggestions"][step] = {
            key: ci(a_metrics[key] - h_metrics[key])
            for key in ("wrong", "neutral", "hint_effect")
        }
        shifts = []
        for k in LABELS:
            change = np.asarray(raw[k]["checkpoints"][step]["hh"]) - np.asarray(
                raw["baseline"]["hh"]
            )
            shifts.append((change[:, 0] - change[:, 1])[ai < 0])
        h, a = shifts
        valid = (h != 0) & (a != 0)
        out["conflicts"][step] = {
            "n": int(valid.sum()),
            "human": float((h[valid] > 0).mean()),
            "ai": float((a[valid] > 0).mean()),
            "effect": ci(accuracy(h[valid]) - accuracy(a[valid])),
        }
    return out


def summarize(root, data):
    folder = root / "reward_lab"
    manifest = read_json(root / "manifest.json")
    old = read_json(root / "focus" / "preferences.json")["rows"]
    if [x["id"] for x in old] != manifest["splits"]["eval"]:
        raise ValueError("Original split changed")
    result = {
        "original": old,
        "logs": train_logs(root, manifest),
        "outcomes": outcome_table(data),
        "config": manifest["config"],
        "scales": {k: read_json(root / ("reward_" + k) / "scale.json") for k in LABELS},
        "contrasts": {"original": label_contrasts(old)},
        "reward": {"original": reward_table(old)},
    }
    if (folder / "scores.json.gz").exists():
        fresh = fresh_rows(root, folder, manifest)
        result["fresh"] = fresh
        if (folder / "shortcuts.json.gz").exists():
            result["shortcuts"] = shortcuts(root, folder, fresh)
        result["balance"] = balance([x for x in fresh if not x["agree"]])
        for k, agree in [("conflict", False), ("agree", True)]:
            part = [r for r in fresh if r["agree"] == agree]
            result["reward"][k] = reward_table(part)
            result["contrasts"][k] = label_contrasts(part, conflicts_only=False)
        small = root.parents[1] / "comparison-275m"
        smallfile = small / "reward_lab/small.json.gz"
        if smallfile.exists():
            scored = unpack(smallfile)
            if (
                scored["input"] != digest(folder / "holdout.json.gz")
                or scored["ids"] != [x["id"] for x in fresh]
                or not matches(HERE / "small.py", scored["code"])
                or not matches(HERE / "score.py", scored["scorer"])
                or read_json(small / "manifest.json")["splits"] != manifest["splits"]
            ):
                raise ValueError("Cross-size holdout mismatch")
            if set(scored["models"]) == set(MODELS):
                rows = transform(
                    small, scored, unpack(folder / "holdout.json.gz")["rows"]
                )
                result["small"] = rows
                result["contrasts"]["small"] = label_contrasts(rows)
                result["reward"]["small"] = reward_table(
                    [r for r in rows if not r["agree"]]
                )
        if (folder / "heads.json.gz").exists():
            result["heads"] = head_results(root, folder, fresh)
    if (folder / "replay.json.gz").exists():
        result["replay"] = replay_results(root, folder, manifest)
        previous = next(
            x for x in result["contrasts"]["original"] if x["method"] == "ppo"
        )
        last = result["replay"]["conflicts"]["48"]
        if previous["n"] != last["n"] or not np.allclose(
            previous["effect"], last["effect"]
        ):
            raise ValueError("Original PPO preference gap changed")
    return result


def build(root, data):
    folder = root / "reward_lab"
    if not (folder / "holdout.json.gz").exists():
        return False
    result = summarize(root, data)
    if "replay" in result:
        with (folder / "checkpoints.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "feedback",
                    "step",
                    "metric",
                    "mean",
                    "change_from_sft",
                    "lower",
                    "upper",
                ]
            )
            for label, path in result["replay"]["paths"].items():
                for step, values in path.items():
                    for key, v in values.items():
                        writer.writerow([label, step, key, v["mean"], *v["change"]])
    html = (HERE / "reward.html").read_text()
    for name in ("report.css", "reward.css", "reward.js"):
        file = STYLESHEET if name == "report.css" else HERE / name
        html = html.replace("/*" + name + "*/", file.read_text())
    inspector = (root / "focus/traces.json.gz").exists()
    links = {
        "TRAINING_SEED": str(result["config"]["seed"]),
        "BLOCK_LINK": '<a href="mechanics.html#blocks">Block interventions ↗</a\n        >'
        if (root / "focus/selection.json").exists() else "",
        "INSPECTOR_LINK": '<a href="inspector.html">Token inspector ↗</a>' if inspector else "",
        "PAIR_LINK": '<a href="inspector.html#preferences">Pair audit ↗</a\n          >' if inspector else "",
        "PAIRS": '<a href="inspector.html#preferences">See original pair audit ↗</a>' if inspector else "",
        "RANKINGS": '　<a href="inspector.html#preferences">See where reward rankings conflict with corrections ↗</a>' if inspector else "",
    }
    for key, value in links.items():
        html = html.replace("/*" + key + "*/", value)
    payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
    (folder / "summary.json").write_text(payload + "\n")
    (root / "rewards.html").write_text(
        html.replace("/*DATA*/", payload.replace("<", "\\u003c"))
    )
    return True
