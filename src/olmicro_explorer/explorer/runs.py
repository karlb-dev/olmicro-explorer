"""Find runs, describe their state and notice when they change.

A run is a directory with manifest.json. Its state comes from files the training loop and
the study scripts already write: <stage>/metrics.jsonl while a stage trains,
<stage>/trained.json when training finishes, <stage>/complete.json after scoring, summary.json after evaluation, and one folder per
study. Colab jobs started by the runtime scripts leave <job>.log, <job>.pid and <job>.exit
beside the run folder; a local collector refreshes them, so their state shows here too.
Nothing in this module writes to a run.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

from .common import TRAINING, label

# Folders inside a run that hold optional studies, with the explorer module they feed.
STUDIES = {
    "mechanics": "pressure",
    "focus": "pressure",
    "campaign": "weights",
    "transfer": "weights",
    "followup": "weights",
    "reward_lab": "training",
    "speaker": "context",
    "reading": "context",
    "judges": "behavior",
}
SKIP = {".git", "node_modules", "__pycache__", ".venv", "explorer-site"}
ACTIVE = 180  # seconds since the last write for a run to count as active
STALLED = 900  # a running stage quiet for this long without a live job is stalled


def slug(rel):
    """'colab-3b/seed-1337' -> 'colab-3b--seed-1337' (URL- and file-name-safe)."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(rel).replace(os.sep, "/").replace("/", "--")).strip("-")
    return text if text and text not in (".", "..") else "run"


def discriminator(path):
    """Distinguish equal relative paths without exporting absolute directories."""
    return hashlib.sha256(os.fsencode(Path(path).resolve())).hexdigest()[:10]


def discover(roots, depth=4):
    """Run directories under each root: [{id, path, root, rel}], sorted by relative path."""
    found = {}
    roots = sorted({Path(p).expanduser().resolve() for p in roots})
    for root in roots:
        if not root.is_dir():
            continue
        name = root.name
        if sum(r.name == name for r in roots) > 1:
            name += "-" + discriminator(root)
        prefix = "" if len(roots) == 1 else name + "--"
        stack = [(root, 0)]
        while stack:
            folder, level = stack.pop()
            if (folder / "manifest.json").is_file() and folder != root:
                rel = folder.relative_to(root).as_posix()
                rid = slug(prefix + rel)
                if rid in found and found[rid]["path"] != folder:
                    rid += "--" + discriminator(folder)
                display = f"{name}/{rel}" if prefix else rel
                found[rid] = {"id": rid, "path": folder, "root": root, "rel": display}
                continue  # a run is a leaf; its stage folders are not runs
            if level >= depth:
                continue
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            for e in entries:
                if e.is_dir(follow_symlinks=False) and e.name not in SKIP and not e.name.startswith("."):
                    stack.append((Path(e.path), level + 1))
    return sorted(found.values(), key=lambda r: r["rel"])


def jobs(folder):
    """Colab or background jobs logged beside a run: <name>.log with .pid and .exit."""
    out = []
    try:
        logs = sorted(p for p in folder.iterdir() if p.suffix == ".log" and p.is_file())
    except OSError:
        return out
    now = time.time()
    for log in logs:
        name = log.stem
        exit_file, pid_file = log.with_suffix(".exit"), log.with_suffix(".pid")
        code = None
        if exit_file.is_file():
            text = exit_file.read_text().strip()
            code = int(text) if re.fullmatch(r"-?\d+", text) else text
        mtime = log.stat().st_mtime
        if code is not None:
            state = "done" if code == 0 else "failed"
        elif pid_file.is_file() and now - mtime < STALLED:
            state = "running"
        else:
            state = "idle"
        out.append({"name": name, "state": state, "exit": code, "updated": mtime, "last": _last_line(log)})
    return out


def _last_line(path, size=4096):
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            f.seek(max(0, end - size))
            lines = [x for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()]
        return lines[-1][:200] if lines else ""
    except OSError:
        return ""


def expected_stages(config):
    methods = set(config.get("methods") or ("dpo", "ppo", "grpo"))
    labels = set(config.get("labels") or ("human", "ai"))
    out = []
    for stage in TRAINING:
        if stage == "sft":
            out.append(stage)
            continue
        kind, src = stage.split("_")
        if src not in labels:
            continue
        if kind == "dpo" and "dpo" in methods:
            out.append(stage)
        elif kind == "reward" and methods & {"ppo", "grpo"}:
            out.append(stage)
        elif kind in methods:
            out.append(stage)
    return out


def planned_updates(config):
    """Updates per stage when the config says enough to know them (Colab configs do)."""
    try:
        from ..progress import schedule

        return schedule(config)
    except Exception:
        return {}


def _count_lines(path):
    try:
        with path.open("rb") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def _tail_json(path):
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            f.seek(max(0, end - 8192))
            lines = [x for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()]
        for line in reversed(lines):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    except OSError:
        pass
    return None


def fingerprint(path):
    """Cheap change detector: file count, total size and newest modification time of the
    run, plus the job logs beside it. Equal fingerprints mean nothing to rebuild."""
    count = size = newest = 0
    stack = [Path(path)]
    while stack:
        folder = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for e in entries:
            if e.name.startswith(".") and e.name != ".":
                continue
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                elif e.is_file(follow_symlinks=False):
                    st = e.stat()
                    count += 1
                    size += st.st_size
                    newest = max(newest, st.st_mtime_ns)
            except OSError:
                continue
    markers = []
    for p in sorted(Path(path).parent.glob("*")):
        if p.suffix in {".log", ".pid", ".exit"}:
            try:
                st = p.stat()
                markers.append((p.name, st.st_size, st.st_mtime_ns))
            except OSError:
                pass
    return f"{count}-{size}-{newest}-{hash(tuple(markers))}"


def status(path, rid=None, rel=None, include_jobs=True):
    """What a run holds and what it is doing, from files alone."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    config = manifest.get("config", {})
    now = time.time()
    plan = planned_updates(config)
    stages = []
    newest = (path / "manifest.json").stat().st_mtime
    for stage in expected_stages(config):
        folder = path / stage
        metrics, done = folder / "metrics.jsonl", folder / "complete.json"
        row = {"id": stage, "label": label(stage), "state": "pending", "steps": 0, "total": plan.get(stage)}
        if not done.is_file():
            done = folder / "trained.json"
        if done.is_file():
            info = json.loads(done.read_text(encoding="utf-8"))
            row.update(state="done", steps=info.get("updates") or _count_lines(metrics), seconds=info.get("train_seconds"))
            row["updated"] = done.stat().st_mtime
            newest = max(newest, row["updated"])
        elif metrics.is_file():
            last = _tail_json(metrics) or {}
            mtime = metrics.stat().st_mtime
            newest = max(newest, mtime)
            row.update(state="running", steps=last.get("step") or _count_lines(metrics), seconds=last.get("seconds"), updated=mtime)
            for k in ("loss", "mean_reward", "accuracy"):
                if isinstance(last.get(k), (int, float)):
                    row["last"] = {"name": k, "value": last[k]}
                    break
        stages.append(row)
    studies = sorted(name for name in STUDIES if (path / name).is_dir())
    files = {name: (path / name).is_file() for name in ("summary.json", "review.jsonl", "ratings.json", "paired.json", "index.html")}
    for name, present in files.items():
        if present:
            newest = max(newest, (path / name).stat().st_mtime)
    job_rows = jobs(path.parent) if include_jobs else []
    running_job = any(j["state"] == "running" for j in job_rows)
    failed_job = any(j["state"] == "failed" for j in job_rows)
    running = [s for s in stages if s["state"] == "running"]
    done = sum(s["state"] == "done" for s in stages)
    if failed_job and not files["summary.json"]:
        phase = "failed"
    elif running:
        quiet = now - running[0].get("updated", now)
        phase = "stalled" if quiet > STALLED and not running_job else "training"
    elif done == 0:
        phase = "starting" if running_job else "empty"
    elif done < len(stages):
        phase = "interrupted" if not running_job else "training"
    elif not files["summary.json"]:
        phase = "evaluating"
    else:
        phase = "complete"
    for j in job_rows:
        newest = max(newest, j["updated"])
    total = sum(s["total"] or 0 for s in stages)
    steps = sum(min(s["steps"], s["total"]) if s["total"] else 0 for s in stages)
    return {
        "id": rid or slug(path.name),
        "rel": rel or path.name,
        "model": manifest.get("model"),
        "size": _size(manifest.get("model", "")),
        "seed": config.get("seed"),
        "device": manifest.get("gpu") or manifest.get("device"),
        "created": (path / "manifest.json").stat().st_mtime,
        "updated": newest,
        "active": running_job or bool(running and now - running[0].get("updated", 0) < ACTIVE),
        "phase": phase,
        "stages": stages,
        "stagesDone": done,
        "progress": round(steps / total, 4) if total else round(done / len(stages), 4) if stages else None,
        "studies": studies,
        "files": files,
        "jobs": job_rows,
        "config": {k: config.get(k) for k in ("probes", "holdout", "sft", "dpo", "rm", "rl", "epochs", "sft_epochs") if k in config},
    }


def _size(model):
    m = re.search(r"(\d+(?:\.\d+)?[mb])", (model or "").lower())
    return m[1].upper() if m else (model or "").split("/")[-1]
