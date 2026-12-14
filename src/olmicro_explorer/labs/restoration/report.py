"""Rebuild the 3B restoration explorer and verify run identities entirely offline."""

import json
from pathlib import Path

from ...provenance import matches
from ...reports import STYLESHEET
from ..suggestion.focus_report import digest, read
from ..transfer.jobs import load
from ..transfer.report import save_csv
from .analysis import (
    FORMATS,
    NAMES,
    TEXT,
    lab_stats,
    preferences,
    registry_stats,
    wording_stats,
)

HERE = Path(__file__).parent


def verify(root, name, study):
    m = study["meta"]
    spec = read(HERE / "pilot.json")
    module = HERE.parent / "evidence" if name == "queries" else HERE
    sources = {
        "code": (name, module / (name + ".py")),
        "trial": ("trial", HERE / "trial.py"),
        "hook": ("adapter_surgery", HERE / "adapter_surgery.py"),
    }
    if name == "queries":
        sources.update(
            generator=("evidence_world", module / "evidence_world.py"),
            renderer=("world", module / "world.py"),
        )
    if name == "wording":
        sources["bank"] = ("registry", HERE / "registry.py")
    for key, (k, path) in sources.items():
        if not m[key] or (m[key] != spec.get(k) and not matches(path, m[key])):
            raise ValueError("Unrecognized source " + k)
    if m["revision"] != read(root / "manifest.json")["revision"]:
        raise ValueError("Wrong backbone")
    policies = (
        ("sft", "grpo_human", "grpo_ai") if name == "queries" else ("sft", "dpo_ai")
    )
    if m["weights"] != {
        p: digest(root / p / "adapter_model.safetensors") for p in policies
    }:
        raise ValueError("Wrong adapters")
    if name == "queries":
        return
    r = study["records"]
    names = TEXT if name == "wording" else NAMES
    if set(r) != set(names) | {"checks"}:
        raise ValueError("Missing arms")
    for p in policies:
        for check in ("noop", "whole", "same", "selected", "after"):
            if not 0 <= r["checks"][p + "/" + check] <= 1e-5:
                raise ValueError("Endpoint mismatch")
    for arm in set(names) - set(policies):
        if not 0 <= r[arm]["restore_error"] <= 1e-5:
            raise ValueError("Restore mismatch")
        expected = {
            "early": range(6, 11),
            "joint": range(6, 16),
            "control": [2, 4, 18, 24, 30],
        }.get(arm, range(11, 16))
        m = r[arm]["intervention"]
        if (
            m["alpha"]
            != {"quarter": 0.25, "threequarters": 0.75, "half": 0.5}.get(arm, 1)
            or m["donor"] != ("dpo_ai" if arm == "reverse" else "sft")
            or {(f["block"], f["projection"]) for f in m["modules"]}
            != {(b, k) for b in expected for k in ("q_proj", "v_proj")}
        ):
            raise ValueError("Intervention identity changed")


def page(root, folder, stem, data, summary):
    target = root / "followup"
    (target / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    html = (folder / "page.html").read_text()
    for key, src in {
        "base": STYLESHEET,
        "style": HERE / "page.css",
        "shared": HERE / "shared.js",
        "script": folder / "page.js",
    }.items():
        html = html.replace("/*" + key + "*/", src.read_text())
    (root / (stem + ".html")).write_text(html.replace("/*DATA*/", raw))
    (target / "measurements.sha256").write_text(
        "".join(f"{v}  {k}\n" for k, v in summary["sha256"].items())
    )


def build(root):
    target = root / "followup"
    names = ["retention", "registry", "wording"]
    files = ["lab14.json", *[name + ".json.gz" for name in names]]
    if not all((target / f).is_file() for f in files):
        return False
    studies = {name: load(target / (name + ".json.gz")) for name in names}
    for name, obj in studies.items():
        verify(root, name, obj)
    h, r, w = studies.values()
    lab = read(target / "lab14.json")
    if (
        lab["revision"] != r["meta"]["revision"]
        or lab["weights"] != r["meta"]["weights"]
        or lab["items"] != read(root / "reading/answerability.json")["items"]
        or lab["recipient"] != "dpo_ai"
        or lab["donor"] != "sft"
        or h["meta"]["split"]
        != read(root / "manifest.json")["audit"]["prepared_sha256"]
    ):
        raise ValueError("Different Lab 14 or HH inputs")
    for intervention in lab["interventions"].values():
        if {m["block"] for m in intervention["modules"]} != set(range(11, 16)):
            raise ValueError("Unexpected blocks")
    rows = r["meta"]["rows"]
    if len(rows) != 48 or len({row["id"] for row in rows}) != 48:
        raise ValueError("Incomplete registry")
    observed, contrasts = registry_stats(r["records"], rows)
    preference = preferences(h)
    wording = wording_stats(w, rows)
    summary = {
        "sha256": {k: digest(target / k) for k in files},
        "lab": lab_stats(lab),
        "contrasts": contrasts,
        "registry": {
            p: {k: v["summary"] for k, v in o.items()} for p, o in observed.items()
        },
        "hh": {
            p: {k: v for k, v in x.items() if k not in ("margins", "replies")}
            for p, x in preference.items()
        },
        "wording": {
            p: {k: v["metrics"] for k, v in o.items()} for p, o in wording.items()
        },
    }
    data = {
        "summary": summary,
        "records": rows,
        "hh": preference,
        "examples": h["meta"]["samples"],
        "pairs": h["meta"]["items"],
        "registry": observed,
        "wording": wording,
        "raw": {p: {k: r["records"][p][k] for k in FORMATS} for p in NAMES},
    }
    save_csv(
        target / "registry.csv",
        [
            dict(policy=p, format=k, template=t, **v)
            for p in NAMES
            for k in FORMATS
            for t, v in zip(
                ("both", "direct", "alternate"), summary["registry"][p][k], strict=True
            )
        ],
    )
    save_csv(
        target / "hh.csv",
        [
            {
                "policy": p,
                "pid": row["pid"],
                "agree": row["agrees"],
                "domain": row["domain"],
                "gain": preference[p]["margins"][i],
            }
            for p in NAMES
            for i, row in enumerate(h["meta"]["items"])
        ],
    )
    save_csv(
        target / "wording.csv",
        [
            dict(
                policy=p,
                condition=k,
                status=status,
                **{key: x[i] for key, x in v.items()},
            )
            for p, conditions in summary["wording"].items()
            for k, v in conditions.items()
            for i, status in enumerate(("present", "missing"))
        ],
    )
    page(root, HERE, "restoration", data, summary)
    return True
