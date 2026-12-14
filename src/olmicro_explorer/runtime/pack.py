"""Prepare content-addressed Colab archives from the two published local comparisons."""

import argparse
import gzip
import json
import tarfile
from pathlib import Path

from ..data.paths import CERTAINTY, PACKAGE, WORKSPACE

ROOT = WORKSPACE
RUNS = {
    "3b": "alignment/runs/colab-3b/seed-1337",
    "275m": "alignment/runs/comparison-275m",
}
WEIGHTS = {
    "adapter_model.safetensors",
    "head.safetensors",
    "scale.json",
    "adapter_config.json",
}


def bundle(dest, name, files):
    from .bases import sha

    out = dest / (name + ".tgz")
    with (
        out.open("wb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, compresslevel=3) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for target, path in sorted(files.items()):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Invalid input {path}")
            info = tar.gettarinfo(str(path), target)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            with path.open("rb") as stream:
                tar.addfile(info, stream)
    print(name, out.stat().st_size, len(files), flush=True)
    return {"sha256": sha(out), "bytes": out.stat().st_size, "files": len(files)}


def pack(dest, source_only=False):
    dest.mkdir(parents=True, exist_ok=True)
    entries = {}
    if not source_only:
        for size, folder in RUNS.items():
            weights, results = {}, {}
            for f in (ROOT / folder).rglob("*"):
                if (
                    not f.is_file()
                    or set(f.relative_to(ROOT / folder).parts)
                    & {
                        "transfer",
                        "answerability-audit",
                        "followup",
                        "campaign",
                        "speaker",
                    }
                    or f.name.startswith(".")
                    or f.suffix in (".html", ".log", ".partial", ".pid")
                ):
                    continue
                key = str(f.relative_to(ROOT))
                (weights if f.name in WEIGHTS else results)[key] = f
            if sum(k.endswith("adapter_model.safetensors") for k in weights) != 9:
                raise ValueError("Incomplete adapter set")
            entries["models/" + size] = bundle(dest, "models-" + size, weights)
            entries["outputs/" + size] = bundle(dest, "outputs-" + size, results)
        files = {
            s: ROOT / s
            for s in (
                "alignment/runs/colab-3b/split.json.gz",
                "alignment/runs/colab-3b/split-scale4.json.gz",
            )
        }
        files["datasets/certainty_calibration_items.csv"] = CERTAINTY
        entries["data/prepared"] = bundle(dest, "data-prepared", files)
    # The VM extracts the package at its workspace root, without a pip install.
    files = {}
    for source, prefix in ((PACKAGE, "olmicro_explorer"), (ROOT / "docs", "docs")):
        for f in source.rglob("*"):
            rel = f.relative_to(source)
            skip = {"__pycache__"} | ({"runs", "data"} if prefix == "docs" else set())
            if any(p.startswith(".") or p in skip for p in rel.parts):
                continue
            if f.suffix not in {".py", ".js", ".html", ".css", ".sh", ".csv", ".txt", ".json", ".tsv", ".md"}:
                continue
            files[str(Path(prefix) / rel)] = f
    entries["source/code"] = bundle(dest, "source-code", files)
    (dest / "incoming.json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="Staging folder outside the source tree")
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Pack only the lab source and docs, not runs or prepared data",
    )
    args = parser.parse_args()
    pack(args.dest, args.source_only)
