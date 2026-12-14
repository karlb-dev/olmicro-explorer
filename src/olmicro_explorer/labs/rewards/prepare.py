"""Freeze the follow-up cohort before scoring any adapters."""

import argparse
import gzip
import json
import random
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoTokenizer

from ...data.corpus import EXPERIMENTS, corpus, digest, split
from ...data.fetch_hh import DATA
from ...models.loader import checkpoint
from ..suggestion.focus_report import digest as sha
from ..suggestion.focus_report import read

SEED = 321337
SIZES = {False: 1024, True: 512}


def holdout(rows, excluded, tokenizer, sizes=SIZES):
    groups = []
    for agree, n in sizes.items():
        eligible = [
            p for p in rows if p.agrees is agree and digest(p.prompt) not in excluded
        ]
        cfg = SimpleNamespace(
            context=192,
            tokens=48,
            holdout=n,
            dpo=0,
            rm=0,
            sft=0,
            rl=0,
            probes=0,
            seed=SEED + int(agree),
        )
        splits, _ = split(eligible, [], [], tokenizer, cfg)
        groups.extend(splits["eval"])
    random.Random(SEED).shuffle(groups)
    ids = {p.pid for p in groups}
    if ids & excluded or len(ids) != len(groups):
        raise ValueError("Leaked prompt")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = args.run
    manifest = read(root / "manifest.json")
    path = root.parent / "split-scale4.json.gz"
    scale = json.loads(gzip.decompress(path.read_bytes()))
    repo, options = checkpoint("3b")
    if scale["audit"]["parent_sha256"] != manifest["audit"]["prepared_sha256"] or (
        repo,
        options["revision"],
    ) != (manifest["model"], manifest["revision"]):
        raise ValueError("Unexpected split")
    used = {r["pid"] for v in scale["splits"].values() for r in v}
    if not all(set(v) <= used for v in manifest["splits"].values()):
        raise ValueError("Missing baseline rows")
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, **options)
    pairs, _, _, audit = corpus(DATA, EXPERIMENTS)
    if audit["sha256"] != manifest["audit"]["sha256"]:
        raise ValueError("HH archive changed")
    sample = holdout(pairs, used, tok)
    payload = {
        "rows": [asdict(v) for v in sample],
        "plan": sha(Path(__file__).with_name("plan.md")),
        "scale": sha(path),
        "seed": SEED,
        "revision": options["revision"],
        "exclude": len(used),
    }
    folder = root / "reward_lab"
    folder.mkdir(exist_ok=True)
    out = folder / "holdout.json.gz"
    with out.open("xb") as f:
        f.write(
            gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0)
        )
    print(len(sample), len(used), sha(out))


if __name__ == "__main__":
    main()
