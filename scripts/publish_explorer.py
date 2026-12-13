"""Build the two-run report locally from the immutable public export and this checkout."""

import argparse
import json
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

from research_report import COMPARISONS, attach

from olmicro_explorer.explorer import experiments, export, findings, site
from olmicro_explorer.explorer.common import dumps
from olmicro_explorer.explorer.provenance import PACKS, REVISION
from olmicro_explorer.explorer.workspace import Workspace
from olmicro_explorer.round4 import release
from olmicro_explorer.round5 import release as answers_release
from olmicro_explorer.studies import atlas

ROOT = Path(__file__).resolve().parents[1]
SET = "olmicro-research"


def load_snapshot(source, scratch):
    if source:
        site.check(source)
        shutil.copytree(source, scratch)
    else:
        tar = scratch.with_suffix(".tar")
        subprocess.run(
            ["git", "archive", REVISION, "-o", str(tar)], cwd=ROOT, check=True
        )
        shutil.unpack_archive(tar, scratch, filter="data")
        tar.unlink()
        site.check(scratch)
    for rid, digests in PACKS.items():
        for file, digest in digests.items():
            if (
                sha256(
                    (scratch / "data" / rid / (file + ".json")).read_bytes()
                ).hexdigest()
                != digest
            ):
                raise ValueError(f"Unexpected {file} input for {rid}")


def update_run(root, run, registry, label, comparison, methods, answers):
    rid = run["id"]
    data = root / "data" / rid
    core = {
        name: json.loads((data / (name + ".json")).read_bytes())
        for name in run["files"]
    }
    cat, status, pack = core["catalog"], core["status"], core["research"]
    cat["run"]["label"] = label
    cat["headline"] = registry["headline"]
    cat["comparisons"] = COMPARISONS
    experiments.configure(cat, pack, root / "studies" / rid, status.get("device"))
    status["studyCount"] = len(cat["studies"]) + len(cat["experiments"])
    cat["modules"].insert(
        1,
        {
            "id": "compare",
            "title": "Compare experiments",
            "question": "Which effects hold across sizes, seeds and judges?",
            "state": "built",
            "group": "Run",
            "files": ["compare"],
            "error": None,
            "meta": {"count": "2 sizes", "text": "Shared study panels"},
        },
    )
    cat["modules"].insert(
        1,
        {
            "id": "methods",
            "title": "Methods lab",
            "question": "Which signals actually move the answer?",
            "state": "built",
            "group": "Run",
            "files": ["methods"],
            "error": None,
            "meta": {"count": "Round 4", "text": "Probe, intervene and compare"},
        },
    )
    cat["modules"].insert(
        1,
        {
            "id": "answers",
            "title": "Answer lab",
            "question": "What gets rewarded and what carries the answer?",
            "state": "built",
            "group": "Run",
            "files": ["answers"],
            "error": None,
            "meta": {"count": "Round 5", "text": "Training, features and circuits"},
        },
    )
    claims = [
        c for c in registry["findings"] if findings.applies(c, rid, next(iter(PACKS)))
    ]
    for claim in claims:
        problems = findings.validate(claim)
        if problems or (claim.get("tab") and claim["tab"] not in cat["experiments"]):
            raise ValueError(f"{claim['id']} invalid {problems}")
    checked = findings.build(claims, core)
    for c in checked["claims"]:
        if c["checkResult"]["status"] != "match":
            raise ValueError(f"{c['id']} failed recheck {c['checkResult']}")
    for mod in cat["modules"]:
        if mod["id"] == "findings":
            mod.update(
                state="built",
                files=["findings"],
                meta={"count": str(len(claims)), "text": "Checked findings"},
            )
    files = set(run["files"]) - {"research"}
    for ext in ("js", "json"):
        (data / ("research." + ext)).unlink()
    updates = {
        "compare": comparison,
        "methods": methods,
        "answers": answers,
        "catalog": cat,
        "status": status,
        "findings": checked,
    }
    for tab in cat["experiments"]:
        updates["research-" + tab] = experiments.payload(pack, tab)
    for name, obj in updates.items():
        export._write(data, rid, name, obj)
    run.update(label=label, files=sorted(files | updates.keys()))
    print(f"{rid} · {len(claims)} findings rechecked · {len(cat['experiments'])} tabs")
    return list(pack)


def build(out, source=None):
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory. {out} already exists.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "site"
        load_snapshot(source, root)
        meta = json.loads((root / "explorer.json").read_bytes())
        registry = Workspace(ROOT).read_set(ROOT / "runsets" / (SET + ".json"))
        meta["set"] = {
            "id": SET,
            **{k: registry[k] for k in ("title", "description", "repo", "headline")},
        }
        meta["appVersion"] = 5
        meta.pop("researchReport")
        (root / "research.html").unlink()
        shutil.copytree(
            export.WEB,
            root,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".*", "__pycache__"),
        )
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        meta["built"] = subprocess.check_output(
            ["git", "show", "-s", "--format=%cI", commit], cwd=ROOT, text=True
        ).strip()
        results = json.loads((ROOT / "runsets/results/round3.json").read_bytes())
        comparison = atlas.build(root / "data", results)
        methods = release.load(ROOT / "runsets/results/round4.json.gz")
        answers = answers_release.load(ROOT / "runsets/results/round5.json.gz")
        order = {}
        for run, entry in zip(meta["runs"], registry["runs"], strict=True):
            if (
                entry["path"].removeprefix("alignment/runs/").replace("/", "--")
                != run["id"]
            ):
                raise ValueError("Unexpected run order")
            order[run["id"]] = update_run(
                root, run, registry, entry["label"], comparison, methods, answers
            )
        meta["provenance"] = {
            "snapshot": REVISION,
            "commit": commit,
            "packs": PACKS,
            "order": order,
            "answers": sha256(dumps(answers).encode()).hexdigest(),
            "methods": sha256(dumps(methods).encode()).hexdigest(),
        }
        meta["provenance"]["comparison"] = sha256(
            dumps(comparison).encode()
        ).hexdigest()
        (root / "explorer.json").write_text(dumps(meta), encoding="utf-8")
        attach(root)
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Use an existing checked-out copy of the pinned public export",
    )
    args = parser.parse_args()
    build(args.output, args.snapshot)
