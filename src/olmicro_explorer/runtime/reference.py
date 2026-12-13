"""Rebuild the published comparison from private measurements and checked-out code."""

import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

from .. import pages
from . import recover
from .pack import RUNS
from .parity import TOLERANCE, explain
from .store import copy, install, read, sha, write

PINNED = read(Path(__file__).with_name("reference_inputs.json"))
PREPARED = (
    "alignment/runs/colab-3b/split.json.gz",
    "alignment/runs/colab-3b/split-scale4.json.gz",
    "datasets/certainty_calibration_items.csv",
)


def unpack(store, key):
    """Install only the requested input archive in this isolated workspace."""
    area, name = key.split("/")
    if key not in PINNED or area not in ("models", "outputs", "data"):
        raise ValueError("Do not restore archived code")
    entry = read(store / "catalog.json")[key]
    if entry["sha256"] != PINNED[key]:
        raise ValueError(f"Unexpected reference archive for {key}")
    archive = f"{name}-{entry['sha256'][:16]}.tgz"
    local = Path("inputs") / archive
    copy(store / area / archive, local, entry["sha256"])
    with tarfile.open(local) as bundle:
        paths = set(bundle.getnames())
        if key == "data/prepared":
            if paths != set(PREPARED):
                raise ValueError("Unexpected prepared data archive")
        else:
            for filename in paths:
                path = Path(filename)
                if (
                    ".." in path.parts
                    or not path.is_relative_to(RUNS[name])
                    or path.suffix in (".html", ".py", ".js", ".sh")
                ):
                    raise ValueError(f"Unexpected file in {key}: {filename}")
    install(local, Path.cwd(), entry)
    return entry["sha256"]


def fingerprint(path):
    """Git's file identifier, including the blob header."""
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def published(repo, *, historical=False):
    """Current public snapshot, or the fixed report paired with the private inputs."""
    revision = (
        PINNED["report_commit"]
        if historical
        else (repo / "pages-revision.txt").read_text().strip()
    )
    if len(revision) != 40 or not all(c in "0123456789abcdef" for c in revision):
        raise ValueError("Invalid pages-revision.txt")
    tree = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", revision], text=True
    )
    expected = {}
    for row in tree.splitlines():
        mode, kind, digest, name = row.split(maxsplit=3)
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError(f"Unexpected snapshot entry: {name}")
        expected[name] = digest
    allowed = pages.PUBLIC
    if not historical and "explorer.json" in expected:
        from ..explorer.site import inventory

        manifest = subprocess.check_output(
            ["git", "-C", repo, "show", f"{revision}:explorer.json"]
        )
        allowed, _, _ = inventory(json.loads(manifest))
    if set(expected) != allowed:
        raise ValueError("Site inventory differs from the reviewed export profile")
    return revision, expected


def compare_site(site, expected):
    return {
        name: {"expected": digest, "actual": current}
        for name, digest in sorted(expected.items())
        if (current := fingerprint(site / name)) != digest
    }


def rebuild(store, repo, *, exact=False):
    from ..report import report

    revision, expected = published(repo, historical=True)
    inputs = {}
    for key in (
        "data/prepared",
        "models/275m",
        "models/3b",
        "outputs/275m",
        "outputs/3b",
    ):
        inputs[key] = unpack(store, key)
        print("Verified", key, flush=True)
    for name in ("measurements", "followup", "campaign-02", "speaker-03"):
        path = store / (name + ".json")
        if not read(path):
            raise FileNotFoundError(path)
        inputs[name] = sha(path)
        if inputs[name] != PINNED[name]:
            raise ValueError(f"Changed measurement inventory: {name}")
    recover.recover(store, reports=False)
    runs = Path("alignment/runs")
    if any(runs.rglob("*.html")):
        raise ValueError("Reference replay requires a workspace without rendered pages")
    for size in ("275m", "3b"):
        print("Rebuilding", size, flush=True)
        report(Path(RUNS[size]))
    site = Path("site")
    pages.export(Path(RUNS["3b"]), site)
    differences = compare_site(site, expected)
    for name, diff in differences.items():
        original = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{revision}:{name}"]
        )
        diff.update(explain(name, original.decode(), (site / name).read_text()))
    failures = [name for name, diff in differences.items() if "error" in diff]
    result = {
        "max_allowed_abs_error": TOLERANCE,
        "failures": failures,
        "code": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "snapshot": revision,
        "inputs": inputs,
        "files": len(expected),
        "identical": len(expected) - len(differences),
        "differences": differences,
    }
    write(Path("reference.json"), result)
    print(
        f"Published files matched exactly: {result['identical']}/{len(expected)}",
        flush=True,
    )
    print(f"Unexplained differences: {len(failures)}", flush=True)
    if failures or (exact and differences):
        raise ValueError("Review reference.json for differences")
    return result
