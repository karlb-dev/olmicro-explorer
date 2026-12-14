"""Export a run set as a static explorer site: `olexp export`, and check one: `olexp check`.

    site/
      index.html, app.css, js/…           the app, unchanged
      explorer.json  explorer.js          the set, its runs and their files
      data/<run>/<file>.json  .js         every module and per-view file of every run

The .js twin of each JSON file lets the site open from disk: browsers refuse fetch() under
file://, but load <script> tags. GitHub Pages serves the JSON. Only built explorer data is
copied, never raw run files; absolute paths and log lines are dropped on the way out.
"""

import json
import re
import shutil
import tempfile
import time
from pathlib import Path

from ..reports import pages
from . import build, details, runs
from .common import dumps
from .server import WEB
from .site import (  # noqa: F401  (re-exported for callers)
    APP_VERSION,
    LIMIT,
    PRIVATE,
    SITE_SCHEMA,
    check,
    site_wrapper,
    wrapper,
)

ABSOLUTE = re.compile(r"(?:/Users|/home|/private|/tmp|/content|[A-Z]:\\)[^\s'\"]*")


def _scrub(text):
    return ABSOLUTE.sub("…", text) if isinstance(text, str) else text


def public(name, obj):
    """Remove machine-specific details before a file leaves this machine."""
    if name == "catalog":
        modules = [{**m, "error": _scrub(m.get("error"))} for m in obj.get("modules", [])]
        obj = {**obj, "modules": modules, "traces": {}, "errors": {k: _scrub(v) for k, v in obj.get("errors", {}).items()},
               "warnings": [_scrub(w) for w in obj.get("warnings", [])]}
    if name == "status":
        obj = {**obj, "jobs": [{k: j[k] for k in ("name", "state", "exit", "updated")} for j in obj.get("jobs", [])], "active": False}
    return obj


def write_payload(data_dir, rid, name, obj):
    text = dumps(obj)
    (data_dir / f"{name}.json").write_text(text, encoding="utf-8")
    (data_dir / f"{name}.js").write_text(wrapper(f"{rid}/{name}", text), encoding="utf-8")
    return len(text.encode("utf-8"))


def write_bookmarks(site, model):
    """Keep direct study URLs and public downloads working."""
    for name in pages.PUBLIC - {"index.html"}:
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(details.legacy_file(site, model, name))


def export(workspace, set_id, out, only=None, log=print):
    """Write the site for one run set (optionally a subset of its runs) to a new folder."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new destination")
    s = workspace.get(set_id)
    if s is None:
        raise KeyError(f"No run set {set_id!r}")
    public_comparison = set_id in ("olmicro-2.7b","olmicro-research")
    known = workspace.runs()
    ids = [rid for rid in s["runs"] if not only or rid in only]
    if not ids:
        raise ValueError("The set has no runs to export")
    t0 = time.time()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        site = Path(tmp) / "site"
        shutil.copytree(WEB, site, ignore=shutil.ignore_patterns(".*", "__pycache__"))
        entries = []
        total = 0
        for rid in ids:
            ref = known[rid]
            data_dir = site / "data" / rid
            data_dir.mkdir(parents=True)
            assets = details.stage(ref, rid, site)
            files = {}
            if ref["kind"] == "snapshot":
                st = {}
                for name in ref["files"]:
                    f = ref["path"] / f"{name}.json"
                    if not f.resolve().is_relative_to(ref["path"].resolve()):
                        raise ValueError(f"Unexpected snapshot file {name!r}")
                    obj = json.loads(f.read_text(encoding="utf-8"))
                    if name == "catalog":
                        obj["studies"] = details.library(assets)
                        obj["run"].update(id=rid, rel=ref["rel"])
                        obj["run"]["label"] = s.get("labels", {}).get(rid) or ref["label"]
                    if name == "status":
                        st = obj = {**obj, "id": rid, "rel": ref["rel"]}
                        if public_comparison:
                            obj["jobs"] = []
                    files[name] = write_payload(data_dir, rid, name, public(name, obj))
            else:
                # The shared Colab parent also holds unrelated pilot and collector jobs.
                core = build.build_core(
                    ref["path"], rid, ref["rel"], workspace.claims_for(set_id, rid),
                    include_jobs=not public_comparison,
                )
                cat = core["catalog"]
                cat["run"]["label"] = s.get("labels", {}).get(rid)
                cat["headline"] = s.get("headline", [])
                for name in build.all_files(core):
                    obj = core.get(name) if name in core else build.build_lazy(core, name)
                    if obj is None:
                        continue
                    files[name] = write_payload(data_dir, rid, name, public(name, obj))
                st = core.get("status", {})
            total += sum(files.values())
            entries.append(
                {
                    "id": rid,
                    "label": s.get("labels", {}).get(rid) or ref.get("label") or ref["rel"],
                    "model": st.get("model"),
                    "size": st.get("size"),
                    "seed": st.get("seed"),
                    "phase": st.get("phase"),
                    "updated": st.get("updated"),
                    "files": sorted(files),
                    "assets": assets,
                }
            )
            log(f"  {rid}: {len(files)} files, {sum(files.values()) / 1e6:.1f} MB")
        meta = {
            "schema": SITE_SCHEMA,
            "appVersion": APP_VERSION,
            "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "set": {k: s.get(k) for k in ("id", "title", "description", "repo", "headline")},
            "runs": entries,
        }
        if s["id"] == "local":
            meta["set"]["description"] = "Selected runs from the local workspace."
        # Keep the original study URLs working on the public 2.7B site.
        if public_comparison and entries[0]["id"] == s["runs"][0] and pages.PUBLIC.issubset(entries[0]["assets"]):
            meta["legacyRun"] = entries[0]["id"]
            write_bookmarks(site, meta["legacyRun"])
        text = dumps(meta)
        (site / "explorer.json").write_text(text, encoding="utf-8")
        (site / "explorer.js").write_text(site_wrapper(text), encoding="utf-8")
        check(site, log=lambda *_: None)
        site.rename(out)
    log(f"Exported {len(entries)} run(s), {total / 1e6:.1f} MB of data, to {out} in {time.time() - t0:.1f} s")
    return meta


def build_run(root, out, claims=None, rid=None, log=print):
    """Write one run's data folder (no app), for scripts and for snapshot use."""
    root = Path(root)
    rid = rid or runs.slug(root.name)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    core = build.build_core(root, rid, root.name, claims)
    n = 0
    for name in build.all_files(core):
        obj = core.get(name) if name in core else build.build_lazy(core, name)
        if obj is not None:
            n += write_payload(out, rid, name, public(name, obj))
    cat = core["catalog"]
    log(f"Built {sum(m['state'] == 'built' for m in cat['modules'])} modules for {rid} ({n / 1e6:.1f} MB) in {cat['seconds']} s")
    for k, v in cat["errors"].items():
        log(f"  {k} failed: {v}")
    for w in cat["warnings"]:
        log(f"  warning: {w}")
    return core
