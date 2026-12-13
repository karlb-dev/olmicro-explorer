"""Bring completed compressed measurements back from the mounted persistent store."""

import argparse
from pathlib import Path

from . import campaign, followup, speaker
from .pack import RUNS
from .store import STORE, copy, install, read, sha

ROOT = Path("alignment/runs/colab-3b/seed-1337/transfer")
RESULTS = ("patches.json.gz", "passages.json.gz", "swaps.json.gz")


def recover(store=STORE, root=ROOT, *, reports=True):
    followup.recover(store)
    campaign.recover(store)
    speaker.recover(store)
    meta = read(store / "measurements.json")
    for file, entry in meta.items():
        if file not in ("passages.json", *RESULTS):
            raise ValueError("Unknown measurement")
        src = (
            store
            / ("data" if file == "passages.json" else "outputs/transfer-1337")
            / file
        )
        copy(src, root / file, entry)
        print("Recovered", file, flush=True)
    if all(f in meta for f in RESULTS):
        (root / "measurements.sha256").write_text(
            "".join(f"{meta[f]}  {f}\n" for f in RESULTS)
        )
    if not reports:
        return
    for size, entry in read(store / "reports/catalog.json").items():
        name = f"explorer-{size}-{entry['sha256'][:12]}.tgz"
        if size not in RUNS or name != entry["file"]:
            raise ValueError("Invalid report catalog")
        install(store / "reports" / name, Path(RUNS[size]), entry)
        print("Restored report", size, flush=True)


def complete(store=STORE, root=ROOT):
    if not campaign.check(store) or not speaker.check(store):
        return False
    if (store / "followup.json").is_file() and not followup.check(store):
        return False
    meta = read(store / "measurements.json")
    report = root.parent / "transfer.html"
    files = ("passages.json", *RESULTS)
    return report.is_file() and all(
        (root / f).is_file() and sha(root / f) == meta.get(f) for f in files
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true")
    if parser.parse_args().complete:
        raise SystemExit(0 if complete() else 1)
    recover()
