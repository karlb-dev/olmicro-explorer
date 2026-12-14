"""Check an exported explorer site with the standard library alone.

`olexp check`, `olexp export` and `python -m olmicro_explorer.reports.pages check` (the GitHub Pages
workflow, which runs without NumPy) all use this module, so it must import nothing else.
"""

import hashlib
import json
import posixpath
import re
from html.parser import HTMLParser
from pathlib import Path

from ..reports import pages
from . import details

APP_VERSION = 7
SITE_SCHEMA = "olmicro-explorer/site@1"
LIMIT = 50_000_000
PRIVATE = re.compile(
    rb"/Users/|/home/|/content/drive/|drive\.google\.com/|-----BEGIN [A-Z ]*PRIVATE KEY|"
    rb"sk-(?:ant-|proj-)[\w-]{20,}|gh[pousr]_[a-zA-Z0-9]{24,}|github_pat_[\w]{20,}|"
    rb"\bhf_[a-zA-Z0-9]{26,}|offline_ai_pref_50k|ANTHROPIC_API_KEY|"
    rb"[\w.+-]+@[\w.-]+\.(?:com|org|edu|net)\b"
)


# Reviewed application files only. An unexpected file anywhere in the export fails the check.
APP_FILES = frozenset({
    "app.css",
    "css/behavior.css",
    "css/context.css",
    "css/pressure.css",
    "css/tokens.css",
    "css/training.css",
    "css/weights.css",
    "explorer.js",
    "explorer.json",
    "favicon.svg",
    "index.html",
    "js/app.js",
    "js/charts.js",
    "js/core.js",
    "js/data.js",
    "js/screens/behavior.js",
    "js/screens/context.js",
    "js/screens/examples.js",
    "js/screens/findings.js",
    "js/screens/overview.js",
    "js/screens/pressure.js",
    "js/screens/runs.js",
    "js/screens/studies.js",
    "js/screens/tokens.js",
    "js/screens/training.js",
    "js/screens/weights.js",
    "js/ui.js",
})


# Version 7 splits the Methods and Compare labs into one module per technique or comparison.
LAB_MODULES = frozenset(
    [f"js/screens/methods/{name}.js" for name in (
        "shared", "depth-map", "linear-probes", "sparse-features", "activation-edits", "head-patching",
        "record-inspector", "training-dynamics", "written-replies", "reward-models", "rank-one-edits",
        "query-prices",
    )]
    + [f"js/screens/compare/{name}.js" for name in (
        "shared", "replication", "reward-transfer", "reward-signals", "evidence-control", "suggestion-gap",
        "candidate-pools", "training-dynamics", "query-cost", "interventions",
    )]
)

def valid_name(name):
    return isinstance(name, str) and name not in (".", "..") and bool(re.fullmatch(r"[A-Za-z0-9._-]+", name))


def site_wrapper(text):
    safe = text.replace("<", "\\u003c")
    return f"window.__OLX_SITE={safe};\n"


def wrapper(key, text):
    """JS twin of a JSON file: registers the object under window.__olx[key]."""
    safe = text.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return f"(window.__olx=window.__olx||{{}})[{json.dumps(key)}]={safe};\n"


def is_site(path):
    """True when a folder holds an exported explorer site."""
    return (Path(path) / "explorer.json").is_file()


class _Refs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for key in ("src", "href"):
            if a.get(key):
                self.refs.append((tag, a[key]))


def inventory(meta):
    """Validate the manifest before either staging or unpacking public files."""
    problems = []
    if meta.get("schema") != SITE_SCHEMA:
        problems.append("explorer.json has an unknown schema")
    expected = set(APP_FILES)
    # Older snapshots use the original application shell.
    if meta.get("appVersion") == 7:
        # Shared lab components and one module per Methods technique and Compare topic.
        expected.update({"js/lab.js", "css/lab.css"} | LAB_MODULES)
    if meta.get("appVersion") == 6:
        # Shared lab components, the mechanism views of the Methods lab and the replication view.
        expected.update({"js/lab.js", "css/lab.css", "js/screens/mechanism.js", "js/screens/replication.js"})
    if meta.get("appVersion") in (5, 6, 7):
        expected.add("js/screens/answers.js")
    if meta.get("appVersion") in (4, 5, 6, 7):
        expected.add("js/screens/methods.js")
    if meta.get("appVersion") in (3, 4, 5, 6, 7):
        expected.update({"js/screens/research.js","css/research.css", "js/screens/compare.js"})
    elif meta.get("appVersion") == 2:
        expected.add("js/screens/research.js")
    elif meta.get("appVersion", 1) != 1:
        raise ValueError("Unknown application version")
    payloads = {"explorer.json": None}
    assets = {}
    run_ids = set()
    if not meta.get("runs"):
        problems.append("No runs listed in explorer.json")
    for run in meta.get("runs", []):
        rid = run.get("id")
        if not valid_name(rid) or rid in run_ids:
            raise ValueError(f"Bad or duplicate run id {rid!r}")
        run_ids.add(rid)
        names = run["files"]
        assets[rid] = set(run.get("assets", []))
        if not assets[rid].issubset(details.ALLOWED):
            raise ValueError(f"Unreviewed study assets in {rid}")
        expected.update(f"studies/{rid}/{name}" for name in assets[rid])
        if not all(map(valid_name, names)) or len(names) != len(set(names)):
            raise ValueError(f"Bad or duplicate data file in {rid}")
        if not {"catalog", "status"}.issubset(names):
            problems.append(f"{rid} needs catalog and status files")
        for name in names:
            key = f"{rid}/{name}"
            payloads[f"data/{key}.json"] = key
            expected.update((f"data/{key}.json", f"data/{key}.js"))
    if "researchReport" in meta:
        if not re.fullmatch(r"[0-9a-f]{64}", str(meta["researchReport"])):
            raise ValueError("Invalid research report digest")
        expected.add("research.html")
    if "legacyRun" in meta:
        rid = meta["legacyRun"]
        if not valid_name(rid) or not pages.PUBLIC.issubset(assets.get(rid, set())):
            raise ValueError("Legacy links require the full public study set")
        expected.update(pages.PUBLIC)
    if problems:
        raise ValueError("Invalid explorer manifest: " + ", ".join(problems))
    return expected, payloads, assets


def check(site, log=print):
    """Validate an exported site: structure, references, JSON, and no private content."""
    site = Path(site)
    problems = []
    paths = list(site.rglob("*"))
    if site.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("Symbolic links are not permitted in the public build")
    meta = json.loads((site / "explorer.json").read_text(encoding="utf-8"))
    expected, payloads, assets = inventory(meta)
    files = {p.relative_to(site).as_posix() for p in paths if p.is_file()}
    if extra := files - expected:
        problems.append(f"Unexpected files: {sorted(extra)[:8]}")
    missing = expected - files
    if missing:
        problems.append(f"Missing files: {sorted(missing)[:8]}")
    for name in sorted(files & expected):
        raw = (site / name).read_bytes()
        if "legacyRun" in meta and name in pages.PUBLIC and name != "index.html":
            rid = meta["legacyRun"]
            if f"studies/{rid}/{name}" in files and raw != details.legacy_file(site, rid, name):
                problems.append(f"Unexpected contents at legacy URL {name}")
        if name == "research.html" and hashlib.sha256(raw).hexdigest() != meta["researchReport"]:
            problems.append("Research report differs from the reviewed snapshot")
        if len(raw) > LIMIT:
            problems.append(f"{name} is larger than {LIMIT // 1_000_000} MB")
        if PRIVATE.search(raw):
            hit = PRIVATE.search(raw)[0][:40].decode("utf-8", "replace")
            problems.append(f"Private-looking content in {name}: {hit!r}")
        if name.endswith(".json"):
            try:
                obj = json.loads(raw)
            except ValueError as e:
                problems.append(f"{name} is not valid JSON: {e}")
                continue
            if name in payloads:
                key = payloads[name]
                text = raw.decode("utf-8")
                twin = name.removesuffix(".json") + ".js"
                js = wrapper(key, text) if key else site_wrapper(text)
                if twin in files and (site / twin).read_bytes() != js.encode("utf-8"):
                    problems.append(f"{twin} differs from {name}")
                if key and key.endswith("/catalog"):
                    rid = key.split("/")[0]
                    if obj.get("run", {}).get("id") != rid:
                        problems.append(f"Wrong run in {name}")
                    if obj.get("studies", []) != details.library(assets[rid]):
                        problems.append(f"Study library differs from exported assets in {name}")
                    for module in obj.get("modules", []):
                        if module.get("state") == "built" and not module.get("files"):
                            problems.append(f"Missing files for {module.get('id')} in {name}")
                        for stem in module.get("files", []):
                            if not valid_name(stem) or f"data/{rid}/{stem}.json" not in payloads:
                                problems.append(f"Unknown module file {stem!r} in {name}")
        if name.endswith(".html"):
            if name.startswith("studies/"):
                _, rid, asset = name.split("/", 2)
                text = raw.decode("utf-8")
                if pages.public_html(asset, text) != text:
                    problems.append(f"Local-only contents in {name}")
                if f"index.html#/{rid}/studies" not in text:
                    problems.append(f"Missing study return link in {name}")
            refs = _Refs()
            refs.feed(raw.decode("utf-8"))
            for tag, ref in refs.refs:
                if re.match(r"[a-z]+:", ref) or ref.startswith("//"):
                    if tag == "script" or not ref.startswith("https://"):
                        problems.append(f"External reference in {name}: {ref}")
                elif not ref.startswith("#"):
                    dest = posixpath.join(posixpath.dirname(name), ref.split("?")[0].split("#")[0])
                    if posixpath.normpath(dest) not in files:
                        problems.append(f"Broken reference in {name}: {ref}")
    if "provenance" in meta:
        from . import provenance

        provenance.verify(site, meta)
    if problems:
        raise ValueError("Site check failed:\n  " + "\n  ".join(problems))
    size = sum((site / f).stat().st_size for f in files)
    log(f"Verified {len(files)} files ({size / 1e6:.1f} MB) for {len(meta.get('runs', []))} run(s).")
    return True
