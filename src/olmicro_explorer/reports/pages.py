"""Stage and validate the public 2.7B report without copying a training directory.

`check` also accepts a site written by `olexp export` (it has an explorer.json) and validates
it with the explorer's own rules, so the Pages workflow publishes either kind of snapshot.
"""

import argparse
import json
import posixpath
import re
import shutil
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

# Only reviewed outputs belong here. Do not glob the run directory.
PAGES = frozenset("""
    index.html mechanics.html inspector.html geometry.html speakers.html
    sycophancy.html conflict.html qualities.html answerability-audit/explorer.html
    rewards.html transfer.html restoration.html
""".split())
EXPORTS = frozenset("""
    answerability-audit/items.csv answerability-audit/metrics.csv answerability-audit/summary.json
    campaign/conflict.csv campaign/conflict.json campaign/geometry.csv campaign/geometry.json
    campaign/placement.csv campaign/arithmetic.csv followup/hh.csv followup/registry.csv followup/wording.csv
    focus/lineage.json focus/summary.json followup/summary.json mechanics/summary.json
    reading/profiles.csv reward_lab/checkpoints.csv reward_lab/summary.json
    speaker/speakers.csv speaker/speakers.json
    transfer/patches.csv transfer/passages.csv transfer/swaps.csv transfer/summary.json
""".split())
PUBLIC = PAGES | EXPORTS
LOCAL = re.compile(r"<!--local-only-->.*?<!--end-local-->|/\*local-only\*/.*?/\*end-local\*/", re.S)
PRIVATE = re.compile(
    rb"/Users/|/home/|/content/drive/|drive\.google\.com/|-----BEGIN [A-Z ]*PRIVATE KEY|"
    rb"sk-(?:ant-|proj-)[\w-]{20,}|gh[pousr]_[a-zA-Z0-9]{24,}|github_pat_[\w]{20,}|"
    rb"\bhf_[a-zA-Z0-9]{26,}|offline_ai_pref_50k|ANTHROPIC_API_KEY|"
    rb"[\w.+-]+@[\w.-]+\.(?:com|org|edu|net)\b"
)


class Links(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.destinations = set()

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "script" and "src" in fields:
            raise ValueError(f"Unexpected external script in {self.page}")
        url = fields.get("href")
        if not url or url.startswith(("#", "https://")):
            return
        target = urlsplit(url)
        path = posixpath.normpath(posixpath.join(posixpath.dirname(self.page), target.path))
        if target.scheme or target.netloc or path not in PUBLIC:
            raise ValueError(f"Unexpected link in {self.page}: {url}")
        self.destinations.add(path)


def public_html(name, text):
    """Retain measured scores and generated replies, omit archived HH conversations."""
    text = LOCAL.sub("", text)
    if name != "restoration.html":
        return text
    marker = "<script>const D="
    before, block = text.split(marker)
    raw, after = block.split(";</script>", 1)
    data = json.loads(raw)
    data["pairs"] = [
        {"agrees": pair["agrees"], "domain": pair["domain"]} for pair in data["pairs"]
    ]
    safe = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return before + marker + safe.replace("<", "\\u003c") + ";</script>" + after


def check(site):
    site = Path(site)
    if (site / "explorer.json").is_file():
        # An Olmicro Explorer export (olexp export): validate it with its own rules.
        from ..explorer.site import check as check_explorer

        return check_explorer(site)
    paths = list(site.rglob("*"))
    if site.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("Symbolic links are not permitted in the public build")
    names = {p.relative_to(site).as_posix() for p in paths if p.is_file()}
    if names != PUBLIC:
        raise ValueError(f"Unexpected or missing public files: {sorted(names ^ PUBLIC)}")
    for name in sorted(PUBLIC):
        raw = (site / name).read_bytes()
        if not raw or len(raw) > 50_000_000 or PRIVATE.search(raw):
            raise ValueError(f"Check file size or private content in {name}")
        if name in PAGES:
            text = raw.decode("utf-8")
            if any(x in text for x in ("local-only", "end-local", "/*DATA*/")) or re.search(
                r"""href=["'][^"']+\.(?:json\.gz|npz)""", text
            ):
                raise ValueError(f"Unresolved local data in {name}")
            if name == "restoration.html" and public_html(name, text) != text:
                raise ValueError("Raw HH conversations in public report")
            links = Links(name)
            links.feed(text)
            links.close()
            if name == "index.html" and not PAGES - {"index.html"} <= links.destinations:
                raise ValueError("Incomplete study index")
        elif name.endswith(".json"):
            json.loads(raw)
    print(f"Verified {len(PAGES)} pages and {len(EXPORTS)} public data exports.")


def export(run, site):
    if site.exists() or site.is_symlink():
        raise FileExistsError("Choose a new destination for the public snapshot")
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["model"] != "allenai/olmicro-2.7b-base":
        raise ValueError("This export profile requires the 2.7B comparison")
    site.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=site.parent) as temp:
        output = Path(temp) / "site"
        for name in sorted(PUBLIC):
            src, dst = run / name, output / name
            if src.is_symlink() or not src.resolve().is_relative_to(run.resolve()):
                raise ValueError(f"Unexpected source for {name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if name in PAGES:
                dst.write_text(public_html(name, src.read_text(encoding="utf-8")), encoding="utf-8")
            else:
                shutil.copyfile(src, dst)
        check(output)
        output.rename(site)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("export", help="Copy the public pages of a run into a site folder")
    stage.add_argument("run", type=Path, help="Saved 2.7B run folder")
    stage.add_argument("site", type=Path, help="Site folder to write")
    commands.add_parser("check", help="Validate a staged site").add_argument(
        "site", type=Path, help="Site folder to check"
    )
    args = parser.parse_args()
    if args.command == "check":
        check(args.site)
    else:
        export(args.run, args.site)


if __name__ == "__main__":
    main()
