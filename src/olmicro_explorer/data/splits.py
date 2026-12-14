"""Freeze a matched comparison split for offline training on another machine."""

import argparse
import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .corpus import EXPERIMENTS, Example, corpus, split
from .fetch_hh import DATA


def save(path, splits, probes, audit, repo, revision, cfg):
    payload = {
        "version": 1,
        "model": repo,
        "revision": revision,
        "split_seed": cfg.seed,
        "context": cfg.context,
        "tokens": cfg.tokens,
        "audit": audit,
        "splits": {k: [asdict(e) for e in v] for k, v in splits.items()},
        "probes": probes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0)
    )


def load(path, repo, revision, cfg):
    """A pilot can use smaller prefixes. Changing the training seed never resplits."""
    data = path.read_bytes()
    obj = json.loads(gzip.decompress(data))
    if (obj["version"], obj["model"], obj["revision"]) != (1, repo, revision):
        raise ValueError("Prepared split is for a different checkpoint or format")
    if cfg.context != obj["context"] or cfg.tokens > obj["tokens"]:
        raise ValueError("Incompatible context or rollout length for prepared split")

    def take(rows, size):
        if size > len(rows):
            raise ValueError("Requested more examples than the prepared split contains")
        return rows[:size]

    splits = {}
    for name in ("eval", "sft", "rl", "dpo", "rm"):
        n = cfg.holdout if name == "eval" else getattr(cfg, name)
        splits[name] = [Example(**x) for x in take(obj["splits"][name], n)]
    ids = [e.pid for group in splits.values() for e in group]
    probes = take(obj["probes"], cfg.probes)
    if len(set(ids)) != len(ids) or len({p[0] for p in probes}) != len(probes):
        raise ValueError("Duplicate prompt in prepared split")
    audit = obj["audit"]
    audit.update(
        split_seed=obj["split_seed"], prepared_sha256=hashlib.sha256(data).hexdigest()
    )
    return splits, probes, audit


def main():
    from transformers import AutoTokenizer

    from ..models.loader import checkpoint
    from ..training.compare import Comparison

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="3b", help="Olmicro size whose tokenizer fixes the split (%(default)s)"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="Output file, such as split.json.gz"
    )
    parser.add_argument(
        "--experiments",
        type=Path,
        default=EXPERIMENTS,
        help="Archived AI preferences and prompts (%(default)s)",
    )
    parser.add_argument(
        "--data", type=Path, default=DATA, help="HH files and optional caches (%(default)s)"
    )
    parser.add_argument(
        "--split-seed", type=int, default=1337, help="Seed that draws the split (%(default)s)"
    )
    args = parser.parse_args()
    cfg = Comparison(seed=args.split_seed)
    repo, options = checkpoint(args.model)
    tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=True, **options)
    matched, other, prompts, audit = corpus(args.data, args.experiments)
    splits, probes = split(matched, other, prompts, tokenizer, cfg)
    save(args.out, splits, probes, audit, repo, options["revision"], cfg)
    print(
        args.out,
        args.out.stat().st_size,
        "bytes",
        {k: len(v) for k, v in splits.items()},
    )


if __name__ == "__main__":
    main()
