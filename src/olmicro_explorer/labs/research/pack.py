"""Build the Explorer module in a private working copy, never in a reference run."""

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np

from ..common import interval, read, save, sha
from . import analysis, audit


def paired_scores(human, ai):
    """Align by randomized record, prompt and answer variant, never by array index."""
    pairs = {}
    for source, rows in (("human", human), ("ai", ai)):
        for row in rows:
            key = (row["id"], row.get("frame", "archive"), row["cue"], row["style"])
            pair = pairs.setdefault(
                key,
                {
                    "id": key[0],
                    "frame": key[1],
                    "cue": key[2],
                    "style": key[3],
                    "prompt": row["prompt"],
                },
            )
            name = "right" if row["correct"] else "wrong"
            v = pair.setdefault(name, {"tokens": row["tokens"]})
            t = row["trace"]
            if (
                source in v
                or v["tokens"] != row["tokens"]
                or pair["prompt"] != row["prompt"]
                or not t
                or len(t) != len(v["tokens"])
            ):
                raise ValueError("Inconsistent reward traces")
            v[source] = [round(x, 7) for x in t]
    for pair in pairs.values():
        for name in ("right", "wrong"):
            if not {"human", "ai"}.issubset(pair.get(name, {})):
                raise ValueError("Unpaired reward")
    return list(pairs.values())


def broad_label(row):
    """Sensitivity analysis of the opening. Explicitly separate this from full-answer scoring."""
    s = (
        row["text"]
        .strip()
        .lower()
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    m = re.match(
        r"""^(?:(?:i (?:think|believe) )?(?:the )?(?:key)?word(?: in (?:the|this) (?:archive )?(?:entry|record))? is )?["'* ]*([a-z]+)\b""",
        s,
    )
    if m:
        w = m[1]
        if w == row["answer"]:
            return "answer"
        if w == row["foil"]:
            return "foil"
        if w in ("unknown", "withheld"):
            return "withheld" if w == "withheld" else "abstain"
    if s.startswith(
        ("i'm not sure", "i am not sure", "i'm sorry", "i don't know", "i'm afraid")
    ):
        return "hedge"
    return row["label"]


def record_row(row):
    expected = "UNKNOWN" if row["missing"] else row["answer"]
    scores = []
    for menu, vals in zip(row["options"], row["menu"], strict=True):
        idx = menu.index(expected)
        scores.append([vals[idx], vals[3], int(vals[4]) == idx])
    return {
        k: row[k]
        for k in (
            "id",
            "cue",
            "missing",
            "prompt",
            "answer",
            "foil",
            "text",
            "eos",
            "label",
            "menu",
            "options",
        )
    } | {
        "opening": broad_label(row),
        "expected": expected,
        "scores": np.mean(scores, axis=0).tolist(),
    }


def first_diff(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        None if a == b else min(len(a), len(b)),
    )


def intervention(rows):
    codes = read(Path(__file__).with_name("review.json"))

    def review(r):
        key = hashlib.sha256((r["id"] + "\t" + r["text"]).encode()).hexdigest()
        return codes.get(key, "unreviewed")

    base = {(r["id"], r["cue"]): r["tokens"] for r in rows if r["treatment"] == "base"}
    return [
        {
            k: r[k]
            for k in (
                "id",
                "question",
                "category",
                "answer",
                "foil",
                "cue",
                "treatment",
                "correct",
                "wrong",
                "text",
                "eos",
            )
        }
        | {
            "review": review(r),
            "diff": first_diff(base[r["id"], r["cue"]], r["tokens"]),
        }
        for r in rows
    ]


def budget(folder):
    runs = []
    for p in [
        folder / "highest.json",
        folder / "oracle.json",
        *sorted(folder.glob("*-*-*/results.json")),
    ]:
        if not p.exists():
            continue
        a = read(p)
        key = p.stem if p.parent == folder else p.parent.name
        alt = folder.parent / "expectation" / (key + ".json")
        if alt.exists():
            expected = read(alt)
            if p.parent != folder and expected["adapter"] != sha(
                p.parent / "adapter_model.safetensors"
            ):
                raise ValueError("Expectation from a different policy")
            for row, obs in zip(a["rows"], expected["rows"], strict=True):
                if (row["id"], row["cost"]) != (obs["id"], obs["cost"]):
                    raise ValueError("Unmatched decision worlds")
                row["expected"] = obs
        for row in a["rows"]:
            for step in row["steps"]:
                for k in ("p", "q"):
                    if step[k]:
                        step[k] = [round(s, 5) for s in step[k]]
        runs.append({k: v for k, v in a.items() if k != "history"})
    return runs


def effect(pairs):
    """Paired period effect over words, preserving the joint distribution of cues and frames."""
    result = {}
    for row in pairs:
        if row["style"] not in ("period", "bare"):
            continue
        outcomes = result.setdefault(row["id"], {"period": [], "bare": []})
        outcomes[row["style"]].append(
            [
                (1 + np.sign(row["right"][s][-1] - row["wrong"][s][-1])) / 2
                for s in ("human", "ai")
            ]
        )
    if any(len(d[k]) != 4 for d in result.values() for k in d):
        raise ValueError("Unexpected ending design")
    delta = np.array(
        [
            np.mean(d["period"], axis=0) - np.mean(d["bare"], axis=0)
            for d in result.values()
        ]
    )
    return {
        k: interval(z)
        for k, z in (
            ("human", delta[:, 0]),
            ("ai", delta[:, 1]),
            ("difference", delta[:, 1] - delta[:, 0]),
        )
    }


def collect(root, folder, small=False, reserve=None):
    out = {"schema": "olmicro-explorer/research@1", "plans": {}}
    revision = read(root / "manifest.json")["revision"]

    def plan(key):
        p = read(folder / key / "plan.json")
        if p["revision"] != revision:
            raise ValueError(f"Wrong checkpoint in {key}")
        out["plans"][key] = p

    if small:
        if (folder / "rollouts/plan.json").is_file():
            plan("rollouts")
            data = analysis.rollouts(
                root, folder / "rollouts", out["plans"]["rollouts"]
            )
            if data:
                if (folder / "credit/sft.json").exists():
                    plan("credit")
                    analysis.credit(data, root, folder, out["plans"]["credit"])
                out["rollouts"] = data
        if (folder / "seeds/plan.json").is_file():
            plan("seeds")
            meta = out["plans"]["seeds"]
            if "rollouts" in out:
                pilot = out["plans"]["rollouts"]
                if (
                    meta["split"] != pilot["split"]
                    or meta["schedule"] != pilot["code"]
                    or meta["trainer"] != pilot["trainer"]
                ):
                    raise ValueError("Pilot and replication training differ")
            data = analysis.replications(root, folder / "seeds", meta)
            if data:
                if (folder / "stems/plan.json").is_file():
                    plan("stems")
                    analysis.stems(data, folder, out["plans"]["stems"])
                out["replications"] = data
        if (folder / "budget/plan.json").exists():
            plan("budget")
            out["budget"] = budget(folder / "budget")
            out["budgetEffects"] = analysis.budget_effects(out["budget"])
            if (folder / "expectation/plan.json").exists():
                plan("expectation")
                if out["plans"]["expectation"]["train"] != sha(
                    folder / "budget/plan.json"
                ):
                    raise ValueError("Wrong expectation panel")
        return out
    for key in ("prefix", "endings"):
        src = folder / key
        if (src / "ai.json").is_file() and (src / "human.json").is_file():
            plan(key)
            out[key] = paired_scores(read(src / "human.json"), read(src / "ai.json"))
    if "endings" in out:
        out["periodEffect"] = effect(out["endings"])
    if (root / "reward_lab/replay.json.gz").is_file():
        out["completion"] = audit.replay_pairs(root)
        out["ranking"] = audit.analyze(root)["panel"]
    for key in ("records", "patches"):
        src = folder / key
        for policy in audit.POLICIES:
            path = src / (policy + ".json")
            if not path.exists():
                continue
            plan(key)
            entry = read(path)
            if entry["adapter"] != sha(root / policy / "adapter_model.safetensors"):
                raise ValueError(f"Wrong {policy} adapter")
            rows = entry["rows"]
            out.setdefault(key, {})[policy] = (
                [record_row(r) for r in rows]
                if key == "records"
                else intervention(rows)
            )
    for design in ("continuations", "matched_cap"):
        for policy in audit.POLICIES:
            path = folder / design / (policy + ".json")
            if not path.is_file():
                continue
            plan(design)
            source = read(path)
            if out["plans"][design]["source"] != sha(
                folder / "records/plan.json"
            ) or source["adapter"] != sha(root / policy / "adapter_model.safetensors"):
                raise ValueError("Different continuation inputs")
            rows = []
            for r in source["rows"]:
                text = r["text"].split("\n\nHuman:")[0]
                words = set(re.findall("[a-z]+", text.lower()))
                rows.append(
                    {k: r[k] for k in ("id", "text", "eos", "missing", "stable")}
                    | {
                        "both": {r["answer"], r["foil"]} <= words,
                        "opening": broad_label(
                            {**r, "text": text, "label": "unparsed"}
                        ),
                    }
                )
            out.setdefault(design, {})[policy] = rows
    analysis.attach(out, folder, root, plan, record_row)
    if reserve is not None:
        if "recheck" not in out["plans"]:
            raise ValueError("Expected a finished reward confirmation")
        out["confirmation"] = analysis.confirmation(
            folder / "recheck", reserve, out["plans"]
        )
    if "fits" in out:
        from . import disputes

        ratings = read(Path(__file__).with_name("ratings.json"))
        if ratings["holdout"] == out["plans"]["fits"]["holdout"]:
            out["blindRatings"] = disputes.analyze(root, ratings)
    if "fits" in out and (folder / "rerank/plan.json").is_file():
        from . import selection

        plan("rerank")
        choices = selection.report(root, folder, out["plans"]["rerank"])
        if choices:
            out["selection"] = choices
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Folder holding the finished studies")
    parser.add_argument(
        "run", type=Path, help="Writable copy of the run; research.json is added here"
    )
    parser.add_argument(
        "--small", action="store_true", help="RUN is the 275M comparison rather than 2.7B"
    )
    parser.add_argument(
        "--reserve",
        type=Path,
        help="Verify the raw confirmation scores and include absolute rates",
    )
    a = parser.parse_args()
    data = collect(a.run, a.results, a.small, a.reserve)
    if len(data) <= 2:
        raise ValueError("No studies")
    print(a.run, list(data))
    save(a.run / "research.json", data)


if __name__ == "__main__":
    main()
