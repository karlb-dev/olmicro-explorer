"""Publish recovery files and portable offline reports to mounted Google Drive."""

import argparse
import importlib.metadata as packages
import os
import platform
import shutil
import tempfile
from pathlib import Path

from . import campaign, followup, speaker
from .pack import RUNS, bundle
from .recover import ROOT
from .store import STORE, copy, read, sha, write


def bootstrap(store):
    here = Path(__file__).parent
    for f in ("restore.sh", "store.py", "resume.sh"):
        copy(here / f, store / f, sha(here / f))
    shutil.copyfile(here / "activate.sh", "activate.sh")
    source = ROOT / "passages.json"
    checksum = sha(source)
    if checksum != "b4488117e1f010e30dd3cf2ab7b8def15e46d13b9522cd5ecd609192afd71451":
        raise ValueError("Wrong passage sample")
    copy(source, store / "data" / source.name, checksum)
    manifest = store / "measurements.json"
    write(manifest, {**read(manifest), source.name: checksum})
    versions = {
        k: packages.version(k)
        for k in (
            "torch",
            "transformers",
            "tokenizers",
            "peft",
            "huggingface-hub",
            "fla-core",
            "flash-linear-attention",
            "triton",
            "numpy",
            "safetensors",
            "accelerate",
        )
    }
    write(
        store / "cache/environment.json",
        {**versions, "python": platform.python_version()},
    )
    (store / "logs").mkdir(exist_ok=True)
    for name in (
        "README.md",
        "TRANSFER.md",
        "FOLLOWUP.md",
        "CAMPAIGN.md",
        "SPEAKER.md",
    ):
        f = Path("docs") / ("runtime/README.md" if name == "README.md" else name)
        if f.exists():
            copy(f, store / name, sha(f))
    print("Recovery files published", flush=True)


def reports(store):
    from ..reports.build import report

    catalog = {}
    for size, folder in RUNS.items():
        root = Path(folder)
        report(root)
        index = (root / "index.html").read_text()
        if size == "3b" and "transfer.html" not in index:
            raise ValueError("Expected complete transfer lab")
        if (store / "followup.json").exists():
            page = "restoration.html" if size == "3b" else "evidence.html"
            for name in (page, "answerability-audit/explorer.html"):
                if name not in index or not (root / name).is_file():
                    raise ValueError(f"Missing {size} follow-up page {name}")
        if (store / campaign.MANIFEST).exists():
            for study in campaign.PAGES[size]:
                if study + ".html" not in index:
                    raise ValueError(f"Missing campaign page {study}")
        if (store / speaker.MANIFEST).exists() and "speakers.html" not in index:
            raise ValueError("Missing speaker study")
        files = {f.name: f for f in root.glob("*.html")}
        for d in (
            ".",
            "reading",
            "reward_lab",
            "transfer",
            "focus",
            "mechanics",
            "followup",
            "campaign",
            "speaker",
            "answerability-audit",
        ):
            for pattern in ("*.csv", "summary.json", "findings.md"):
                for f in (root / d).glob(pattern):
                    files[str(f.relative_to(root))] = f
        for pattern in (
            "answerability-audit/explorer.html",
            "followup/measurements.sha256",
            "campaign/*.json",
            "speaker/*.json",
            "speaker/*.json.gz",
            "reading/*.json",
            "focus/*.json",
            "focus/traces.json.gz",
            "focus/edit.npz",
            "mechanics/*.json",
            "mechanics/*.npz",
        ):
            for f in root.glob(pattern):
                files[str(f.relative_to(root))] = f
        with tempfile.TemporaryDirectory() as tmp:
            name = "explorer-" + size
            entry = bundle(Path(tmp), name, files)
            file = name + "-" + entry["sha256"][:12] + ".tgz"
            copy(Path(tmp) / (name + ".tgz"), store / "reports" / file, entry["sha256"])
            catalog[size] = dict(entry, file=file)
    write(store / "reports/catalog.json", catalog)
    print("Both report bundles verified", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bootstrap-only", action="store_true")
    args = p.parse_args()
    if not os.path.ismount("/content/drive") or not (STORE / "catalog.json").exists():
        p.error("Mount Drive and install the catalog first")
    bootstrap(STORE)
    if not args.bootstrap_only:
        followup.publish(STORE)
        campaign.publish(STORE)
        speaker.publish(STORE)
        reports(STORE)
        meta = read(STORE / "measurements.json")
        for name in ("patches", "passages", "swaps"):
            path = ROOT / (name + ".json.gz")
            meta[path.name] = sha(path)
            copy(path, STORE / "outputs/transfer-1337" / path.name, meta[path.name])
        write(STORE / "measurements.json", meta)
        print("Complete measurements persisted", flush=True)


if __name__ == "__main__":
    main()
