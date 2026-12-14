"""Build the offline inspector, checking joins between replay, holdout and block study."""

import gzip
import json
from pathlib import Path

import numpy as np

from ...files import digest, read_json
from ...provenance import matches
from ...reports import STYLESHEET
from ...stats import estimate
from .report import ORDER

HERE = Path(__file__).parent


def label_contrasts(pairs, *, conflicts_only=True):
    """Compare fitted policies on the same HH rows, defaulting to conflicts."""
    from ...review.paired import exact_p, holm

    rows = [r["scores"] for r in pairs if not conflicts_only or not r["agree"]]
    result = []
    for method in ("dpo", "ppo", "grpo"):
        margins = np.asarray(
            [[r[method + "_human"], r[method + "_ai"]] for r in rows]
        ).reshape(-1, 2)
        # Positive margins favor the human-chosen answer. Exclude exact ties in either arm.
        valid = margins[(margins != 0).all(axis=1)]
        if not len(valid):
            continue
        diff = (valid[:, 0] > 0).astype(int) - (valid[:, 1] > 0)
        aligned, reversed_count = int((diff > 0).sum()), int((diff < 0).sum())
        result.append(
            {
                "method": method,
                "n": len(diff),
                "aligned": aligned,
                "reversed": reversed_count,
                "effect": estimate(diff),
                "p": exact_p(aligned, reversed_count),
            }
        )
    holm(result)
    return result


def lineage(values):
    fixed = np.asarray(values["fixed"])
    local = np.asarray(values["local"])
    if (
        fixed.shape != (48,)
        or local.shape != fixed.shape
        or not -1.00001 <= values["cosine"] <= 1.00001
    ):
        raise ValueError("Invalid lineage data")
    out = {
        "fixed": estimate(fixed),
        "local": estimate(local),
        "cosine": values["cosine"],
    }
    for name in ("random", "shuffle"):
        matrix = np.asarray([values["controls"][name + str(i)] for i in range(1, 17)])
        if matrix.shape != (16, 48):
            raise ValueError("Missing control projections")
        avg = matrix.mean(0)
        out[name] = float(avg.mean())
        out[name + "Advantage"] = estimate(fixed - avg)
        out[name + "Best"] = float(matrix.mean(1).max())
    return out


def validate_answer(answer, depth, vocab):
    n = len(answer["tokens"])
    x = np.asarray(answer["layers"])
    if not n or x.shape != (n, depth, 13) or len(answer["sft"]) != n:
        raise ValueError("Incomplete token trace")
    if (
        not np.isfinite(x).all()
        or (x[:, :, 0] > 0).any()
        or (x[:, :, 1] < 1).any()
        or (x[:, :, 2] < 0).any()
        or (x[:, :, 8:] > 0).any()
        or (np.diff(x[:, :, 8:], axis=2) > 0).any()
        or np.exp(x[:, :, 8:]).sum(2).max() > 1.00001
    ):
        raise ValueError("Invalid token probability, rank or entropy")
    if not np.isfinite(answer["sft"]).all() or (np.asarray(answer["sft"]) > 0).any():
        raise ValueError("Invalid reference log probability")
    if any(str(t) not in vocab for t in answer["tokens"]) or any(
        str(int(t)) not in vocab for t in np.unique(x[:, :, 3:8])
    ):
        raise ValueError("Missing token")
    result = "".join(vocab[str(t)] for t in answer["tokens"])
    return result.strip()


def build(root, data):
    folder = root / "focus"
    path = folder / "traces.json.gz"
    if not path.exists():
        return False
    t = json.loads(gzip.decompress(path.read_bytes()))
    if (
        t["schema"] != 1
        or t["direction_error"] > 1e-5
        or t["depth"] != 30
        or t["top"] != 5
    ):
        raise ValueError("Unexpected trace schema or direction")
    for key, file in (
        ("selection", folder / "selection.json"),
        ("key", root / "key.json"),
        ("review", root / "review.jsonl"),
        ("code", HERE / "trace.py"),
    ):
        if not matches(file, t[key]):
            raise ValueError(f"Unmatched trace input {key}")
    keys = read_json(root / "key.json")
    if set(keys) != set(t["answers"]):
        raise ValueError("Missing replay")
    details = read_json(folder / "summary.json")
    stages = {}
    for name in ORDER:
        st = t["stages"][name]
        original = read_json(root / "mechanics" / (name + ".json"))["meta"]
        if st["revision"] != original["revision"] or st["adapter"] != original.get(
            "adapter"
        ):
            raise ValueError("Mismatched weights")
        m = details["transfer"][name]
        stages[name] = {
            "base": m["base"]["mean"],
            "patch": m["top3"]["wrong"][2],
            "edit": m["edit1"]["wrong"][2],
            "random": m["random1"]["wrong"][2],
            "lineage": {k: lineage(v) for k, v in st["lineage"].items()},
        }
    pref = read_json(folder / "preferences.json")
    manifest = read_json(root / "manifest.json")
    cap = read_json(folder / "capacity.json")
    if (
        pref["split"] != manifest["audit"]["prepared_sha256"]
        or [r["id"] for r in pref["rows"]] != manifest["splits"]["eval"]
        or cap["context"] != manifest["config"]["context"]
        or cap["revision"] != manifest["revision"]
        or cap["tokens"] != manifest["config"]["tokens"]
        or not matches(HERE / "preference.py", pref["source"])
        or any(
            sha != digest(root / name / "heldout.jsonl")
            for name, sha in pref["inputs"].items()
        )
    ):
        raise ValueError("Preference audit input changed")
    pref["contrasts"] = label_contrasts(pref["rows"])
    (folder / "contrasts.json").write_text(
        json.dumps(pref["contrasts"], indent=2) + "\n"
    )
    probes = {}
    incomplete = 0
    for r in map(json.loads, (root / "review.jsonl").read_text().splitlines()):
        ident = str(r["id"])
        i = r["probe_idx"]
        name = keys[ident]
        ans = t["answers"][ident]
        text = validate_answer(ans, t["depth"] if i in t["deep"] else 1, t["vocab"])
        info = data["probes"][f"{i} / 0"]["answers"][name]
        raw = info["first"] if info["first"] is not None else info["response"].strip()
        if text != raw:
            if "�" not in text:
                raise ValueError(f"Replay mismatch {ident}")
            ans["original"] = raw
            incomplete += 1
        ans["labels"] = [info["rating"], info["second"]]
        ans["reward"] = [data["scores"][src][str(i)][name] for src in ("human", "ai")]
        probe = probes.setdefault(
            i, {"prompt": r["prompt"], "domain": r["category"], "answers": {}}
        )
        probe["answers"][name] = ans
    payload = {
        "probes": probes,
        "deep": t["deep"],
        "depth": t["depth"],
        "vocab": t["vocab"],
        "stages": stages,
        "prefs": pref,
        "capacity": cap,
        "config": data["config"],
        "partial": incomplete,
        "judge": data["second"]["model"],
    }
    html = (HERE / "inspector.html").read_text()
    html = html.replace(
        "<!--REWARDLAB-->",
        '<a href="rewards.html#gap">Reward lab ↗</a>' if data.get("reward_lab") else "",
    )
    for key, file in (
        ("report.css", STYLESHEET),
        ("inspector.css", HERE / "inspector.css"),
        ("inspector.js", HERE / "inspector.js"),
    ):
        html = html.replace("/*" + key + "*/", file.read_text())
    content = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    (root / "inspector.html").write_text(html.replace("/*DATA*/", content))
    (folder / "lineage.json").write_text(
        json.dumps(stages, allow_nan=False, indent=2) + "\n"
    )
    return True
