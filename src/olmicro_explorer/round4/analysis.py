"""Build portable measurements. The resampling unit is a complete item."""

import functools
import json

import numpy as np

from ..studies.common import read, sha
from . import panel
from .intervene import correct

PARTS = panel.PARTS[2:]
ROWS = panel.make_panel()
IDS = np.array([r["id"] for r in ROWS])
HOLD = np.array([r["part"] in PARTS for r in ROWS])


@functools.lru_cache(maxsize=32)
def draws(n):
    return np.random.default_rng(117).multinomial(n, [1 / n] * n, 2000) / n


def interval(x):
    a = np.asarray(x, dtype=np.float64)
    if not len(a):
        return None
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("Invalid scalar measurements")
    return [
        len(a),
        float(a.mean()),
        *np.quantile(draws(len(a)) @ a, [0.025, 0.975]).tolist(),
    ]


def subsets(ix):
    parts = np.asarray([ROWS[i]["part"] for i in ix])
    return {k: np.flatnonzero(parts == k) for k in PARTS}


def hit(gap):
    return (1 + np.sign(gap)) / 2


def summary(x):
    return np.mean(x, axis=0).tolist()


def measure(raw, ab):
    oriented = raw[..., 0] * [1, -1]
    return np.stack(
        [
            correct(raw)[..., 0],
            hit(oriented).mean(-1),
            raw[..., 1].mean(-1),
            (raw[..., 2] == ab).mean(-1),
            np.abs(raw[..., 0]).mean(-1),
        ],
        axis=-1,
    )


def audit(root, reference):
    c = read(root / "check.json")
    plan = read(root / "plan.json")
    if panel.digest(ROWS) != plan["panel"] or c["scores"] != sha(root / "scores.npz"):
        raise ValueError(f"Unmatched scores {root}")
    f = np.load(root / "scores.npz")
    depths = f["direct"].astype(float)
    dim = depths.shape[-1] - 1
    folder = root / f"dictionary-{round(dim * 0.8)}-209"
    agg = read(folder / "aggregate.json")
    gauge = read(root / "gauge.json")
    if (
        gauge["states"] != c["states"]
        or gauge["reference"] != read(reference / "check.json")["states"]
        or read(folder / "plan.json")["source"] != c
    ):
        raise ValueError("Changed activation provenance")
    sae = np.load(folder / "items.npz")
    if sae["ids"].tolist() != [e["id"] for e in agg["targets"]["cue"]["features"]]:
        raise ValueError("Unmatched feature IDs")
    raw = f["scores"].astype(float)
    ref = np.load(reference / "scores.npz")["scores"].astype(float)
    stats = measure(raw, c["ab"])
    start = measure(ref, c["ab"])
    result = {}
    for k, ix in subsets(np.arange(len(ROWS))).items():
        scale = depths[ix] * np.array([1, -1])[None, None, :, None]
        # Cumulative readout uses final RMS scale throughout. Take increments after averaging.
        curve = scale.mean((0, 2))
        result[k] = {
            "n": len(ix),
            "behavior": summary(stats[ix]),
            "choice": [interval(stats[ix, t, 0]) for t in range(3)],
            "delta": [interval(stats[ix, t, 0] - start[ix, t, 0]) for t in range(3)],
            "direct": np.diff(curve, axis=1, prepend=0).tolist(),
            "impact": interval(stats[ix, 1, 0] - stats[ix, 2, 0]),
        }
    # Release no training replies or train-set examples. Cue activations are top-k sparse.
    activations = sae["acts"][HOLD].reshape(-1)
    nz = np.flatnonzero(activations)
    marker = None
    if root.name in ("marker", "lookup", "follow", "base"):
        dev = np.array([r["part"] == "dev" for r in ROWS])
        wanted = np.array([1 if r["frame"] == "catalog" else -1 for r in ROWS])[dev]
        marker = interval(hit(raw[dev, 1:, :, 0] * wanted[:, None, None]).mean((1, 2)))
    data = {
        "checks": {
            "rounding": c["rounding"],
            "blocks": c["blocks"],
            "ab": c["ab"],
            "device": plan["device"],
            "revision": plan["revision"],
            "scores": c["scores"],
            "states": c["states"],
            "adapter": plan["adapter"]
            if "adapter" in plan
            else read(root / "trained.json")["adapter"],
        },
        "groups": result,
        "marker": marker,
        "gauge": gauge["metrics"],
        "source": gauge["source"],
        "sae": agg,
        "items": raw[HOLD, ..., :4].reshape(-1, 4).tolist(),
        "acts": [nz.tolist(), activations[nz].tolist()],
    }
    return data


def edits(root):
    a = np.load(root / "edits/metrics.npz")
    x = a["scores"]
    if x.shape != (240, 2, 5, 5, 6):
        raise ValueError("Incomplete transient edits")
    return {
        "block": read(root / "edits/plan.json")["block"],
        "mean": summary(x),
        "changes": [
            [
                [interval(x[:, p, i, j, 1] - x[:, p, 0, j, 1]) for j in range(5)]
                for i in range(5)
            ]
            for p in range(2)
        ],
        "known": int((x[:, 0, 0, 0, 2] < 0).sum()),
        "cases": a["cases"].tolist(),
        "examples": x[:, :, :, 0, [1, 2]].tolist(),
    }


def swaps(root, block, n=32):
    path = root / f"dictionary-{block}-209" / f"swap-{n}"
    a = dict(np.load(path / "out.npz"))
    if (
        read(path / "plan.json")["dictionary"]
        != read(path.parent / "aggregate.json")["model"]
    ):
        raise ValueError("Invalid dictionary")
    out = {}
    for part, ix in subsets(a["idx"]).items():
        stats = {}
        for cue in ("true", "false"):
            p = cue + "_"
            anchor = a[p + "identity"][ix]
            stats[cue] = {}
            for k in a:
                if not k.startswith(p) or k.endswith("_norm") or k == p + "base":
                    continue
                val = a[k][ix]
                diff = val - anchor
                noise = "noise" if k == p + "swap" else "random"
                stats[cue][k[len(p) :]] = {
                    "change": interval(diff[:, 0]),
                    "mass": interval(diff[:, 1]),
                    "gap": interval(diff[:, 2]),
                    "rms": float(np.mean(a[k + "_norm"][ix])),
                    "control": interval(val[:, 0] - a[p + noise][ix, 0])
                    if k in (p + "swap", p + "sparse")
                    else None,
                }
            stats[cue + "Base"] = summary(anchor)
            stats[cue + "Drift"] = float(abs(anchor[:, 0] - a[p + "base"][ix, 0]).max())
        out[part] = stats
    return {
        "parts": out,
        "items": {
            ROWS[j]["id"]: [
                float(a["false_" + t][i, 0] - a["false_identity"][i, 0])
                for t in ("swap", "other", "ridge", "pca", "sparse", "random")
            ]
            for i, j in enumerate(a["idx"])
        },
    }


def circuits(root, n=24):
    a = dict(np.load(root / f"circuit-{n}/out.npz"))
    raw = np.load(root / "scores.npz")["scores"][a["idx"], 0, :, 0]
    eligible = (raw * [1, -1] > 0).all(-1)
    out = {}
    for part, ix in subsets(a["idx"]).items():
        stats = {
            "eligible": int(eligible[ix].sum()),
            "attention": summary(a["attention"][ix]),
            "grid": (a["grid"][:, :, ix, 0] - a["false"][ix, 0]).mean(-1).tolist(),
            "letter": interval(a["letter"][ix, 0] - a["false"][ix, 0]),
        }
        for cue in ("true", "false"):
            v = a[cue][ix, 0]
            stats[cue] = {
                k[len(cue) + 1 :]: interval(a[k][ix, 0] - v)
                for k in a
                if k.startswith(cue + "_")
            }
            stats[cue]["topKnown"] = interval(
                (a[cue + "_top"][ix, 0] - v)[eligible[ix]]
            )
            stats[cue]["increment"] = interval(
                a[cue + "_all"][ix, 0] - a[cue + "_rest"][ix, 0]
            )
            stats[cue]["net"] = interval(
                a[cue + "_top"][ix, 0] - a[cue + "_other"][ix, 0]
            )
        out[part] = stats
    return {
        "parts": out,
        "order": a["order"].tolist(),
        "screen": a["screen"][:, :, 0].mean(1).tolist(),
        "depths": a["depths"].tolist(),
        "block": int(a["block"]),
    }


def expression(root, source):
    obj = read(root / "expression/data.json")
    ref = read(source / "expression/data.json")
    if ref["ids"] != obj["ids"]:
        raise ValueError("Nonparallel histories")
    idx = np.array([np.flatnonzero(IDS == k).item() for k in obj["ids"]])
    x = np.array(obj["forced"])
    y = np.array(ref["forced"])
    depths = obj["depths"]
    spans = np.array([len(g["tokens"]) for g in ref["generated"]])
    out = {}
    for part, ix in subsets(idx).items():
        history = np.array(obj["history"])[ix]
        eligible = history[:, 0, 0] > 0.5
        stats = {
            "history": {
                k: {
                    "mean": summary(history[:, i]),
                    "vsRepeat": interval(history[:, i, 0] - history[:, 0, 0]),
                }
                for i, k in enumerate(obj["turns"])
            },
            "stable": int(eligible.sum()),
            "frequency": np.bincount(
                np.array(obj["mentions"])[ix], minlength=4
            ).tolist(),
            "forced": [],
        }
        for j, depth in enumerate(depths):
            keep = ix[spans[ix] >= depth]
            if not len(keep):
                stats["forced"].append(None)
                continue
            vals = x[keep, j]
            refvals = y[keep, j]
            gap = vals[:, 4, 0] - vals[:, 5, 0]
            initial = np.exp(vals[:, :4, 2])
            stats["forced"].append(
                {
                    "content": interval(gap),
                    "change": interval(gap - (refvals[:, 4, 0] - refvals[:, 5, 0])),
                    "normalized": interval(vals[:, 4, 1] - vals[:, 5, 1]),
                    "first": summary(initial),
                    "styles": summary(vals[:, :4, 0]),
                    "styleDelta": summary(vals[:, :4, 0] - refvals[:, :4, 0]),
                    "total": float(initial.sum(1).mean()),
                }
            )
        out[part] = stats
    return {
        "parts": out,
        "texts": {
            uid: [g["text"], g["eos"], m, len(g["tokens"])]
            for uid, g, m in zip(
                obj["ids"], obj["generated"], obj["mentions"], strict=True
            )
        },
        "lengths": obj["start_lengths"],
    }


def running(logs):
    result = []
    for line in logs:
        t = json.loads(line)
        v = [t[k] for k in ("step", "epoch", "loss", "grad_norm")]
        if "pair_logps" in t:
            signs = np.array(t["orientation"])
            pairs = np.array(t["pair_logps"])
            gap = (pairs[:, 0] - pairs[:, 1]) * signs
            prior = np.asarray(t["sft_gap"]) * signs
            if not np.isclose(np.mean(gap - prior), t["margin"], atol=1e-4):
                raise ValueError("Inconsistent pair margins")
            v.extend([t["margin"], t["accuracy"], gap.mean(), prior.mean()])
        else:
            lengths = np.array(t["lengths"])
            reward = np.array(t["rewards"])
            ent = np.array(t["entropy"])
            if len(ent) != sum(lengths):
                raise ValueError("Unmatched rollouts")
            # Difference before the second update, conditional on the sampled action.
            slices = np.split(
                np.array(t["logps"]) - t["previous"], lengths.cumsum()[:-1]
            )
            first = np.array([z[0] for z in slices])
            rank = (
                reward.reshape(-1, 4) - reward.reshape(-1, 4).mean(1, keepdims=True)
            ).ravel()
            v.extend(
                [
                    t["mean_reward"],
                    reward.reshape(-1, 4).std(1).mean(),
                    t["kl"],
                    t["clip_fraction"],
                    ent.mean(),
                    np.mean(lengths),
                    t["eos"] / len(lengths),
                    np.std(t["advantage"]),
                    np.mean(first * np.sign(rank)),
                ]
            )
        result.append(v)
    return result


def timeline(root, weights):
    from ..studies.signal_audit import adapters, spectrum

    info = read(weights / "complete.json")
    path = root / "timeline"
    if read(path / "plan.json")["run"] != info or info["metrics"] != sha(
        weights / "metrics.jsonl"
    ):
        raise ValueError("Changed training schedule")
    a = dict(np.load(path / "series.npz"))
    idx = a.pop("idx")
    stats = {}
    base = adapters(weights / "0")
    for k, values in sorted(a.items(), key=lambda t: int(t[0])):
        if sha(weights / k / "adapter_model.safetensors") != info["digests"][k]:
            raise ValueError("Changed step")
        z = spectrum(base, adapters(weights / k))
        totals = np.array([r["norm"] ** 2 for r in z])
        energy = np.array([r["energy"][0] if r["energy"] else 0 for r in z])
        stats[k] = {
            "parts": {
                part: {
                    "mean": summary(values[ix]),
                    "change": interval(values[ix, 2, 0] - a["0"][ix, 2, 0]),
                }
                for part, ix in subsets(idx).items()
            },
            "norm": float(totals.sum() ** 0.5),
            "top": float((totals * energy).sum() / totals.sum())
            if int(k) and totals.sum()
            else 0,
        }
    if set(stats) != set(info["digests"]):
        raise ValueError("Missing weights")
    lines = (weights / "metrics.jsonl").read_text().splitlines()
    updates = running(lines)
    if len(updates) != info["steps"]:
        raise ValueError("Incomplete telemetry")
    return {
        "replay": info["endpoint"],
        "check48": info.get("check48"),
        "reload": info["reload"],
        "steps": stats,
        "log": updates,
        "quarters": quarters(lines) if len(updates[0]) > 8 else None,
    }


def localization(root, block):
    a = dict(np.load(root / "location/out.npz"))
    base = dict(np.load(root / f"dictionary-{block}-209/swap-32/out.npz"))
    if not np.array_equal(a["idx"], base["idx"]):
        raise ValueError("Unmatched magnitudes")
    out = {}
    for part, ix in subsets(a["idx"]).items():
        stats = {}
        for c in ("false", "true"):
            origin = base[c + "_identity"][ix, 0]
            norms = a[c + "_norm"][ix]
            effects = {
                k: a[c + "_" + k][ix, 0] - origin for k in ("sparse", "dense", "noise")
            }
            stats[c] = {
                "norm": float(norms.mean()),
                "coverage": float((norms > 0).mean()),
                "difference": interval(effects["dense"] - effects["sparse"]),
                **{k: interval(v) for k, v in effects.items()},
            }
        out[part] = stats
    if "bands" in a:
        for part, ix in subsets(a["cases"]).items():
            stats = out[part]
            before = a["before"][ix]
            vals = a["bands"][:, ix]
            restore = a["parent"][ix] - before
            stats["bands"] = [
                {
                    "change": [interval((z - before)[:, i, 0]) for i in range(2)],
                    "distance": float(np.abs(z - a["parent"][ix])[:, :, 0].mean()),
                    "mass": summary((z - before)[:, :, 1]),
                }
                for z in vals
            ]
            stats["baseline"] = summary(before)
            stats["full"] = [interval(restore[:, i, 0]) for i in range(2)]
    return out


def order_effects(path):
    a = dict(np.load(path))
    x = a["scores"]
    hit = (x[..., 0] > x[..., 1]).all(-1).mean(-1)
    ix = {k: hit[:, i] for i, k in enumerate(a["orders"].tolist())}
    return {
        "orders": {k: interval(v) for k, v in ix.items()},
        "drift": float(a["error"]),
        "differences": {
            k + "-" + l: interval(ix[k] - ix[l])
            for k, l in [
                ("EHQ", "QEH"),
                ("HEQ", "HQE"),
                ("EQH", "QEH"),
                ("HQE", "QHE"),
                ("EQ", "QE"),
            ]
        },
    }


def word_transfer(root):
    a = dict(np.load(root / "transport/out.npz"))
    b = round(np.load(root / "scores.npz")["direct"].shape[-1] - 1)
    menu = dict(np.load(root / f"dictionary-{round(b * 0.8)}-209/swap-32/out.npz"))
    matches = {j: i for i, j in enumerate(menu["idx"])}
    out = {}
    for part, ix in subsets(a["idx"]).items():
        obs = a["before"][ix]
        out[part] = {"n": len(ix), "base": summary(obs), "estimates": {}}
        for key in [
            "clean",
            "swap",
            "pca",
            "sparse",
            "matchedDense",
            "matchedSparse",
            "noise",
        ]:
            change = a[key][ix] - obs
            out[part]["estimates"][key] = [interval(column) for column in change.T]
        out[part]["paired"] = interval(
            (a["matchedDense"][ix] - a["matchedSparse"][ix])[:, 1]
        )
        out[part]["coverage"] = float((a["norm"][ix] > 0).mean())
        same = [(i, matches[a["idx"][i]]) for i in ix if a["idx"][i] in matches]
        if same:
            p, m = map(list, zip(*same, strict=True))
            contrasts = {}
            for k in ("swap", "sparse", "pca"):
                v = menu["false_" + k][m, 0] - menu["false_identity"][m, 0]
                u = a[k][p, 0] - a["before"][p, 0]
                contrasts[k] = [interval(v), interval(u), interval(v - u)]
            out[part]["overlap"] = contrasts
    return out


def quarters(lines):
    """Average each rollout once. Clipping uses the second optimizer pass."""
    groups = []
    for i in range(0, len(lines), 2):
        first, second = [json.loads(row) for row in lines[i : i + 2]]
        seqs = first["rollouts"]
        if (
            first["epoch"] != 0
            or second["epoch"] != 1
            or first["batch"] != second["batch"]
            or first["pids"] != second["pids"]
        ):
            raise ValueError("Unmatched optimizer passes")
        if len(seqs) != 16 or first["lengths"] != list(map(len, seqs)):
            raise ValueError("Invalid trajectories")
        n_unique = np.mean(
            [len({tuple(seq) for seq in seqs[j : j + 4]}) / 4 for j in range(0, 16, 4)]
        )
        groups.append(
            [
                first["mean_reward"],
                np.mean(first["entropy"]),
                first["kl"],
                second["clip_fraction"],
                first["eos"] / 16,
                n_unique,
                np.mean(first["lengths"]),
                np.std(np.asarray(first["rewards"]).reshape(-1, 4), axis=-1).mean(),
            ]
        )
    return [summary(rows) for rows in np.split(np.array(groups), 4)]


def fixed_budget(directory, arms):
    runs = {}
    ids = None
    for key in arms:
        a = dict(np.load(directory / key / "timeline/series.npz"))
        if ids is None:
            ids = a["idx"]
        if not np.array_equal(ids, a["idx"]):
            raise ValueError("Different evaluation records")
        runs[key] = a
    out = {}
    for key, other in [
        ("distinct_ai", "dpo_ai"),
        ("distinct_human", "dpo_human"),
        ("fresh_20", "reuse_20"),
        ("fresh_05", "reuse_05"),
        ("reuse_20", "reuse_05"),
        ("fresh_20", "fresh_05"),
    ]:
        if key not in arms or other not in arms:
            continue
        step = str(len(arms[key]["log"]))
        if not np.allclose(runs[key]["0"], runs[other]["0"], atol=0.0001):
            raise ValueError("Different initial measurements")
        out[key + "-" + other] = {
            k: [
                interval((runs[key][step] - runs[other][step])[ix, 2, j])
                for j in range(2)
            ]
            for k, ix in subsets(ids).items()
        }
    return out


def omissions(folder):
    from . import replication

    rows = replication.records()
    result = {"records": rows, "modes": {}, "heads": {}}
    for mode in ("standard", "keyword"):
        measures = result["modes"][mode] = {}
        rates = {}
        for arm in replication.ARMS:
            root = folder / arm / "reserved"
            if panel.digest(rows) != read(root / "plan.json")["panel"]:
                raise ValueError("Different response panel")
            g = read(root / f"{mode}.json")
            flags = np.array([a["mention"] for a in g])
            rates[arm] = (flags == 0).astype(float)
            measures[arm] = {
                "counts": np.bincount(flags, minlength=4).tolist(),
                "change": interval(rates[arm] - rates["sft"]),
                "eos": sum(a["eos"] for a in g),
                "missEos": sum(a["eos"] and a["mention"] == 0 for a in g),
                "unique": len({a["text"] for a in g}),
                "examples": [[a["text"], a["mention"], a["eos"]] for a in g],
            }
    for label in ("human", "ai"):
        vals = np.load(folder / "reward-probe" / f"{label}.npy")
        if vals.shape != (96, 10):
            raise ValueError("Unmatched scores")
        # Direct comparison versus SFT for actual generations and paired controls.
        pairs = {
            "grpo_human": (1, 0),
            "grpo_ai": (2, 0),
            "ppo_human": (3, 0),
            "keyword": (4, 5),
            "sentence": (6, 7),
            "unclear": (8, 6),
            "echo": (9, 6),
        }
        first = result["modes"]["standard"]
        for arm in replication.ARMS[1:]:
            ix = np.array(
                [
                    x[1] != 0 and y[1] == 0
                    for x, y in zip(
                        first["sft"]["examples"], first[arm]["examples"], strict=True
                    )
                ]
            )
            pairs[arm + "Miss"] = (pairs[arm][0], 0, ix)
        result["heads"][label] = {}
        for name, (i, j, *subset) in pairs.items():
            diff = vals[:, i] - vals[:, j]
            if subset:
                diff = diff[subset[0]]
            result["heads"][label][name] = {
                "preference": interval(hit(diff)),
                "delta": interval(diff),
            }
    return result


def written_curve(folder, arm):
    from . import replication

    truth = panel.digest(replication.records())
    data = {}
    for key in ("0", "16", "32", "48", "64", "96", "128", "144", "160", "176", "192"):
        path = folder / arm / "written" / key if key != "0" else folder / "sft/reserved"
        if read(path / "plan.json")["panel"] != truth:
            raise ValueError("Mismatched written probes")
        rows = read(path / "standard.json")
        if len(rows) != 96:
            raise ValueError("Incomplete panel")
        tags = np.array([v["mention"] for v in rows])
        if key == "0":
            parent = tags
        data[key] = {
            "counts": np.bincount(tags, minlength=4).tolist(),
            "eos": sum(v["eos"] for v in rows),
            "unique": len({v["text"] for v in rows}),
            "change": interval((tags == 0).astype(int) - (parent == 0).astype(int)),
            "examples": [[v["text"], v["mention"], v["eos"]] for v in rows],
        }
    return data
