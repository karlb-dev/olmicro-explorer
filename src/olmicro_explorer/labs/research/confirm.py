"""Reserve a confirmation sample outside all fitted splits and the diagnostic holdout."""

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

from transformers import AutoTokenizer

from ...data.corpus import corpus
from ...models.loader import checkpoint
from ..common import read, sha
from ..rewards.prepare import holdout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    split = a.run.parent / "split-scale4.json.gz"
    dev = a.run / "reward_lab/holdout.json.gz"
    m = read(a.run / "manifest.json")
    scale = json.loads(gzip.decompress(split.read_bytes()))
    if scale["audit"]["parent_sha256"] != m["audit"]["prepared_sha256"]:
        raise ValueError("Unexpected parent")
    exclude = {x["pid"] for v in scale["splits"].values() for x in v}
    exclude.update(
        x["pid"] for x in json.loads(gzip.decompress(dev.read_bytes()))["rows"]
    )
    repo, options = checkpoint("3b")
    if (repo, options["revision"]) != (m["model"], m["revision"]):
        raise ValueError("Wrong revision")
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, **options)
    pairs, _, _, audit = corpus(a.data, a.data / "experiments")
    if audit["sha256"] != m["audit"]["sha256"]:
        raise ValueError("Archive changed")
    sample = holdout(pairs, exclude, tok, sizes={False: 1024, True: 1024})
    record = {
        "split": sha(split),
        "holdout": sha(dev),
        "revision": m["revision"],
        "excluded": len(exclude),
        "rows": [asdict(x) for x in sample],
    }
    with a.dest.open("xb") as f:
        f.write(
            gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0)
        )
    print("Reserved", len(sample), "excluded", len(exclude), sha(a.dest))


if __name__ == "__main__":
    main()
