"""Build the complete learning app from the source tree and public measurements."""

import argparse
import json
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

from research_report import COMPARISONS, attach

from olmicro_explorer.explorer import collection, experiments, export, findings, site
from olmicro_explorer.explorer.common import dumps
from olmicro_explorer.explorer.provenance import PACKS, REVISION
from olmicro_explorer.explorer.workspace import Workspace
from olmicro_explorer.labs.answers import release as answers
from olmicro_explorer.labs.methods import release as methods
from olmicro_explorer.labs.research import atlas

ROOT = Path(__file__).resolve().parents[1]
SET = "olmicro-research"
LABS = {
    "answers": (
        "Answer lab",
        "What gets rewarded and what carries the answer?",
        "Training, features and circuits",
    ),
    "methods": (
        "Methods lab",
        "Which signals actually move the answer?",
        "Probes and interventions",
    ),
    "compare": (
        "Compare experiments",
        "Which effects hold across sizes, seeds and judges?",
        "Matched models and prompts",
    ),
}


def modules():
    return [
        {
            "id": key,
            "title": title,
            "question": question,
            "state": "built",
            "group": "Run",
            "files": [key],
            "error": None,
            "meta": {"count": "", "text": description},
        }
        for key, (title, question, description) in LABS.items()
    ]


def study_data(root):
    datasets = collection.DATASETS
    replications = json.loads((datasets / "replications.json").read_bytes())
    return {
        "answers": answers.load(datasets / "answer_lab.json.gz"),
        "methods": methods.load(datasets / "method_lab.json.gz"),
        "compare": atlas.build(root / "data", replications),
    }


def checked_findings(registry, model, core):
    claims = [
        claim
        for claim in registry["findings"]
        if findings.applies(claim, model, next(iter(PACKS)))
    ]
    for claim in claims:
        problems = findings.validate(claim)
        if problems or (
            claim.get("tab") and claim["tab"] not in core["catalog"]["experiments"]
        ):
            raise ValueError(f"{claim['id']} invalid {problems}")
    checked = findings.build(claims, core)
    for claim in checked["claims"]:
        if claim["checkResult"]["status"] != "match":
            raise ValueError(f"{claim['id']} failed recheck {claim['checkResult']}")
    return checked


def build_model(root, run, registry, entry, studies):
    model = run["id"]
    if entry["path"].removeprefix("alignment/runs/").replace("/", "--") != model:
        raise ValueError("Unexpected model order")
    data = root / "data" / model
    core = {
        key: json.loads((data / f"{key}.json").read_bytes()) for key in run["files"]
    }
    catalog, status, pack = core["catalog"], core["status"], core.pop("research")
    run["label"] = catalog["run"]["label"] = entry["label"]
    catalog["headline"] = registry["headline"]
    catalog["comparisons"] = COMPARISONS
    experiments.configure(catalog, pack, root / "studies" / model, status.get("device"))
    status["studyCount"] = len(catalog["studies"]) + len(catalog["experiments"])
    catalog["modules"][1:1] = modules()
    core["findings"] = checked_findings(registry, model, {**core, "research": pack})
    count = len(core["findings"]["claims"])
    for module in catalog["modules"]:
        if module["id"] == "findings":
            module.update(
                state="built",
                files=["findings"],
                meta={"count": str(count), "text": "Checked findings"},
            )

    (data / "research.json").unlink()
    core.update(studies)
    for tab in catalog["experiments"]:
        core["research-" + tab] = experiments.payload(pack, tab)
    for key, payload in core.items():
        export.write_payload(data, model, key, payload)
    run["files"] = sorted(core)
    print(f"{model} · {count} findings rechecked · {len(catalog['experiments'])} tabs")
    return list(pack)


def revision():
    """Link to matching source on GitHub when running from a checkout or source ZIP."""
    if (ROOT / ".git").exists() and shutil.which("git"):
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    return "main"


def build(out):
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory. {out} already exists.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "site"
        shutil.copytree(
            export.WEB, root, ignore=shutil.ignore_patterns(".*", "__pycache__")
        )
        runs = collection.stage(root)
        registry = Workspace(ROOT).read_set(ROOT / "runsets" / (SET + ".json"))
        studies = study_data(root)
        order = {
            run["id"]: build_model(root, run, registry, entry, studies)
            for run, entry in zip(runs, registry["runs"], strict=True)
        }
        export.write_bookmarks(root, runs[0]["id"])
        meta = {
            "schema": site.SITE_SCHEMA,
            "appVersion": site.APP_VERSION,
            "set": {
                "id": SET,
                **{
                    k: registry[k] for k in ("title", "description", "repo", "headline")
                },
            },
            "runs": runs,
            "legacyRun": runs[0]["id"],
            "provenance": {
                "snapshot": REVISION,
                "commit": revision(),
                "packs": PACKS,
                "order": order,
                "comparison": sha256(dumps(studies["compare"]).encode()).hexdigest(),
                "answers": sha256(dumps(studies["answers"]).encode()).hexdigest(),
                "methods": sha256(dumps(studies["methods"]).encode()).hexdigest(),
            },
        }
        (root / "explorer.json").write_text(dumps(meta), encoding="utf-8")
        attach(root)
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
