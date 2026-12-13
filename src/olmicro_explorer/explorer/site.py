"""Check an exported explorer site with the standard library alone.

`olexp check`, `olexp export` and `python -m olmicro_explorer.pages check` (the GitHub Pages
workflow, which runs without NumPy) all use this module, so it must import nothing else.
"""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

SITE_SCHEMA = "olmicro-explorer/site@1"
LIMIT = 50_000_000
PRIVATE = re.compile(
    rb"/Users/|/home/|/content/drive/|drive\.google\.com/|-----BEGIN [A-Z ]*PRIVATE KEY|"
    rb"sk-(?:ant-|proj-)[\w-]{20,}|gh[pousr]_[a-zA-Z0-9]{24,}|github_pat_[\w]{20,}|"
    rb"\bhf_[a-zA-Z0-9]{26,}|offline_ai_pref_50k|ANTHROPIC_API_KEY|"
    rb"[\w.+-]+@[\w.-]+\.(?:com|org|edu|net)\b"
)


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


def check(site, log=print):
    """Validate an exported site: structure, references, JSON, and no private content."""
    site = Path(site)
    problems = []
    paths = list(site.rglob("*"))
    if site.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("Symbolic links are not permitted in the public build")
    meta = json.loads((site / "explorer.json").read_text(encoding="utf-8"))
    if meta.get("schema") != SITE_SCHEMA:
        problems.append("explorer.json has an unknown schema")
    expected = {"index.html", "explorer.json", "explorer.js"}
    for run in meta.get("runs", []):
        if not re.fullmatch(r"[A-Za-z0-9._-]+", run["id"]):
            problems.append(f"Bad run id {run['id']!r}")
            continue
        for name in run["files"]:
            for ext in (".json", ".js"):
                expected.add(f"data/{run['id']}/{name}{ext}")
    files = {p.relative_to(site).as_posix() for p in paths if p.is_file()}
    data_files = {f for f in files if f.startswith("data/")}
    listed = {f for f in expected if f.startswith("data/")}
    if data_files != listed:
        problems.append(f"Data files differ from explorer.json: {sorted(data_files ^ listed)[:8]}")
    missing = expected - files
    if missing:
        problems.append(f"Missing files: {sorted(missing)[:8]}")
    for name in sorted(files):
        raw = (site / name).read_bytes()
        if len(raw) > LIMIT:
            problems.append(f"{name} is larger than {LIMIT // 1_000_000} MB")
        if PRIVATE.search(raw):
            hit = PRIVATE.search(raw)[0][:40].decode("utf-8", "replace")
            problems.append(f"Private-looking content in {name}: {hit!r}")
        if name.endswith(".json"):
            try:
                json.loads(raw)
            except ValueError as e:
                problems.append(f"{name} is not valid JSON: {e}")
        if name.endswith(".html"):
            refs = _Refs()
            refs.feed(raw.decode("utf-8"))
            for tag, ref in refs.refs:
                if re.match(r"[a-z]+:", ref) or ref.startswith("//"):
                    if tag == "script" or not ref.startswith("https://"):
                        problems.append(f"External reference in {name}: {ref}")
                elif not ref.startswith("#") and ref.split("?")[0].split("#")[0] not in files:
                    problems.append(f"Broken reference in {name}: {ref}")
    if problems:
        raise ValueError("Site check failed:\n  " + "\n  ".join(problems))
    size = sum((site / f).stat().st_size for f in files)
    log(f"Verified {len(files)} files ({size / 1e6:.1f} MB) for {len(meta.get('runs', []))} run(s).")
    return True
