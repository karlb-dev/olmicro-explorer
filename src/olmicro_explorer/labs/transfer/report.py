"""Build a self-contained transfer explorer from the three finished 3B studies."""

import csv
import json
from pathlib import Path

import numpy as np

from ...provenance import matches
from ...reports import STYLESHEET
from ..suggestion.focus_report import digest, read
from .analysis import POLICIES, RECIPIENTS, SUITES, attention, evidence, transfers
from .jobs import load

HERE = Path(__file__).parent
STUDIES = ("patches", "passages", "swaps")


def verify(root, experiments):
    revision = read(root / "manifest.json")["revision"]
    provenance = {}
    for k, job in experiments.items():
        m = job["meta"]
        weights = {
            p: digest(root / p / "adapter_model.safetensors")
            for p in (RECIPIENTS if k == "swaps" else POLICIES)
        }
        if (
            m["weights"] != weights
            or m["revision"] != revision
            or not matches(HERE / (k + ".py"), m["code"])
        ):
            raise ValueError(f"Unexpected {k} provenance")
        provenance[k] = digest(root / f"transfer/{k}.json.gz")
    p, e, s = (experiments[k]["meta"] for k in STUDIES)
    if (
        p["heads"] != [9, 5, 10]
        or set(p["suites"]) != set(SUITES)
        or any(len(v) != 48 for v in p["suites"].values())
        or not matches(HERE.parent / "suggestion/neutral.py", p["neutral_code"])
        or p["selection"] != digest(root / "focus/selection.json")
        or not matches(HERE / "prepare.py", e["prompt"])
        or s["scorer"] != e["code"]
        or s["starts"] != list(range(0, 30, 5))
        or s["size"] != 5
        or s["lab"] != digest(root / "reading/answerability.json")
        or not (s["sha"] == e["sha"] == digest(root / "transfer/passages.json"))
    ):
        raise ValueError("Different transfer inputs")
    return provenance


def save_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(root):
    folder = root / "transfer"
    inputs = {k: folder / f"{k}.json.gz" for k in STUDIES}
    if not all(f.exists() for f in inputs.values()):
        return False
    jobs = {k: load(f) for k, f in inputs.items()}
    counts = {k: len(j["records"]) for k, j in jobs.items()}
    if counts != {"patches": 21, "passages": 7, "swaps": 38}:
        return False
    provenance = verify(root, jobs)
    patches, passages, swaps = (jobs[k]["records"] for k in STUDIES)
    rows = read(folder / "passages.json")["rows"]
    lab = read(root / "reading/answerability.json")["items"]
    questions = [
        {**q, "article": row["article"]} for row in rows for q in row["questions"]
    ]
    overview, gaps = attention(patches)
    summary, contrast, replies = evidence(passages, rows)
    effects, detail, intervals = transfers(swaps, lab, questions)
    # The same prompts and endpoint weights are scored by two separate processes.
    for p in RECIPIENTS:
        reference = np.array(passages[p]["choices"]).reshape(-1, 4)
        if not np.allclose(reference, swaps[p + "/base"]["passage"], atol=1e-6):
            raise ValueError(f"Endpoint drift for {p}")
    report = {
        "patches": overview,
        "gaps": gaps,
        "evidence": summary,
        "contrast": contrast,
        "swaps": effects,
        "swap_intervals": intervals,
        "sha256": provenance,
    }
    (folder / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    (folder / "measurements.sha256").write_text(
        "".join(f"{sha}  {k}.json.gz\n" for k, sha in provenance.items())
    )
    save_csv(
        folder / "patches.csv",
        [
            {
                "policy": k.split("/")[0],
                "suite": k.split("/")[1],
                "edit": k.split("/")[2],
                "wrong_false": v["false"],
                "wrong_true": v["true"],
                "wrong_neutral": v["neutral"],
                "mass": v["mass"],
                "greedy_wrong": v["wrong_greedy"],
                "change": v["change"][0],
                "lo": v["change"][1],
                "hi": v["change"][2],
                "cost": v["cost"][0],
                "cost_lo": v["cost"][1],
                "cost_hi": v["cost"][2],
            }
            for k, v in overview.items()
        ],
    )
    save_csv(
        folder / "passages.csv",
        [
            {
                "policy": p,
                "id": q["id"],
                "article": rows[i // 2]["article"],
                "missing": q["missing"],
                "p": x["p"],
                "mass": x["mass"],
                "invalid": x["invalid"],
                "spread": x["spread"],
                "greedy": x["greedy"],
                "unknown": x["unknown"],
                "em": x["em"],
                "f1": x["f1"],
                "eos": x["eos"],
            }
            for p in POLICIES
            for i, (q, x) in enumerate(zip(questions, replies[p], strict=True))
        ],
    )
    save_csv(
        folder / "swaps.csv",
        [
            dict(task=t, condition=k, **v)
            for t in effects
            for k, v in effects[t].items()
        ],
    )
    data = {
        "stats": report,
        "policies": POLICIES,
        "lab": lab,
        "passages": rows,
        "replies": replies,
        "swaps": detail,
        "suites": jobs["patches"]["meta"]["suites"],
        "patches": {k: v["values"] for k, v in patches.items()},
    }
    html = (HERE / "page.html").read_text()
    for name, path in (
        ("../report.css", STYLESHEET),
        ("page.css", HERE / "page.css"),
        ("page.js", HERE / "page.js"),
    ):
        html = html.replace("/*" + name + "*/", path.read_text())
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    (root / "transfer.html").write_text(
        html.replace("/*DATA*/", payload.replace("<", "\\u003c"))
    )
    return True
