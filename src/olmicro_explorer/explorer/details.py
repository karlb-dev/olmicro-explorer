"""Expose the reviewed study pages and supporting tables, never the run directory."""

import posixpath
import re
from pathlib import Path
from urllib.parse import urlsplit

from ..reports import home, pages

# The smaller run also has the evidence, training and credit studies.
ALLOWED = (
    pages.PUBLIC
    | set(home.STUDIES)
    | {
        "campaign/credit.csv",
        "campaign/credit.json",
        "campaign/training.csv",
        "campaign/training.json",
    }
)
LINK = re.compile(r'\bhref="([^"]+)"')
BACK = re.compile(r"(?:\.\./)*index\.html(?:#/[A-Za-z0-9._-]+/studies)?$")


def root_for(ref):
    if ref["kind"] == "snapshot":
        return ref["site"] / "studies" / ref["source_id"]
    return ref["path"]


def available(root):
    """Only link the files actually present in this (possibly partial) run."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        return set()
    base = root.resolve()
    files = {
        name
        for name in ALLOWED
        if (root / name).is_file()
        and (root / name).resolve().is_relative_to(base)
        and not (root / name).is_symlink()
    }
    if not files.intersection(home.STUDIES):
        return set()
    # Older one-page run reports can contain training examples. Only include the study hub.
    if "index.html" in files:
        start = root / "index.html"
        with start.open(encoding="utf-8") as stream:
            if "· Olmicro Explorer</title>" not in stream.read(2048):
                files.remove("index.html")
    return files


def library(files):
    return [
        {"path": path, "group": group, "title": title, "description": desc}
        for path, (group, title, desc) in home.STUDIES.items()
        if path in files
    ]


def study_header(raw):
    """Normalize the heading of archived policy studies without touching embedded replies."""
    return raw.replace(b"<b>/</b> CAMPAIGN 02</div>", b"<b>/</b> POLICY STUDY</div>", 1)


def read(root, name, rid, files):
    """Apply the public Pages rules and give every page a route back to this run."""
    if name not in files or name not in ALLOWED:
        raise KeyError(name)
    path = root / name
    if not name.endswith(".html"):
        return path.read_bytes()
    text = pages.public_html(name, path.read_text(encoding="utf-8"))
    back = "../" * (2 + name.count("/")) + f"index.html#/{rid}/studies"

    def adapt(match):
        href = match[1]
        if BACK.fullmatch(href):
            return f'href="{back}"'
        if href.startswith(("#", "https://")):
            return match[0]
        target = posixpath.normpath(
            posixpath.join(posixpath.dirname(name), urlsplit(href).path)
        )
        if target in ALLOWED and target not in files:
            return 'aria-disabled="true" title="Not recorded for this run"'
        return match[0]

    # Only change static anchors, never prompts, responses or script templates.
    header, sep, rest = text.partition("<script")
    header = LINK.sub(adapt, header)
    if "default-src 'none'" not in header and 'rel="icon"' not in header:
        icon = "../" * (2 + name.count("/")) + "favicon.svg"
        header = header.replace("</head>", f'<link rel="icon" href="{icon}"></head>', 1)
    if name == "index.html" and back not in header:
        header = header.replace(
            "<body>", f'<body><a href="{back}">← Study library</a>', 1
        )
    return study_header((header + sep + rest).encode("utf-8"))


def legacy_file(site, rid, name):
    """Preserve the old public downloads and bookmarked study links."""
    dest = f"studies/{rid}/{name}"
    if name in pages.EXPORTS:
        return (site / dest).read_bytes()
    # Relative URLs work both on disk and under a GitHub Pages project prefix.
    target = "../" * name.count("/") + dest
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>Olmicro Explorer</title>"
        f'<script>location.replace("{target}" + location.search + location.hash)</script>'
        f'<a href="{target}">Open this study in Olmicro Explorer</a></html>\n'
    ).encode()


def stage(ref, rid, site):
    root = root_for(ref)
    files = available(root)
    for name in sorted(files):
        target = site / "studies" / rid / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(read(root, name, rid, files))
    return sorted(files)
