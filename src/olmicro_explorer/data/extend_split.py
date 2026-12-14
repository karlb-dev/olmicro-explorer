"""Extend the frozen 3B split with unused HH prompts and retain every original prefix."""

import argparse
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from transformers import AutoTokenizer

from ..models.loader import checkpoint
from ..training.compare import Comparison
from .corpus import EXPERIMENTS, corpus, digest, split
from .fetch_hh import DATA
from .splits import load, save


def extend(matched, other, tokenizer, original, cfg, factor):
    if factor < 2:
        raise ValueError("Expected a factor of at least two")
    used = {r.pid for group in original.values() for r in group}
    matched = [r for r in matched if digest(r.prompt) not in used]
    other = [r for r in other if digest(r.prompt) not in used]
    extra = replace(
        cfg,
        holdout=0,
        probes=0,
        sft=0,
        dpo=cfg.dpo * (factor - 1),
        rm=cfg.rm * (factor - 1),
        rl=cfg.rl * (factor - 1),
    )
    new, _ = split(matched, other, [], tokenizer, extra)
    merged = {k: rows + new[k] for k, rows in original.items()}
    ids = [r.pid for group in merged.values() for r in group]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated prompt")
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run folder trained on the original split")
    parser.add_argument(
        "--out", type=Path, required=True, help="Output file for the extended split"
    )
    parser.add_argument(
        "--factor",
        type=int,
        default=4,
        help="Multiply the DPO, reward and RL pools by this factor, at least 2 (%(default)s)",
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh split destination")
    source = args.run.parent / "split.json.gz"
    m = json.loads((args.run / "manifest.json").read_text())
    repo, options = checkpoint("3b")
    if (repo, options["revision"]) != (m["model"], m["revision"]) or hashlib.sha256(
        source.read_bytes()
    ).hexdigest() != m["audit"]["prepared_sha256"]:
        raise ValueError("Split or revision changed")
    cfg = Comparison(**m["config"])
    original, probes, meta = load(source, repo, m["revision"], cfg)
    if {k: [x.pid for x in v] for k, v in original.items()} != m["splits"] or [
        x[0] for x in probes
    ] != m["probe_ids"]:
        raise ValueError("Parent split differs from completed run")
    tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=True, **options)
    matched, other, _, audit = corpus(DATA, EXPERIMENTS)
    if audit["sha256"] != meta["sha256"]:
        raise ValueError("HH source changed")
    merged = extend(matched, other, tokenizer, original, cfg, args.factor)
    audit["parent_sha256"] = meta["prepared_sha256"]
    audit["parent_counts"] = {k: len(v) for k, v in original.items()}
    audit["scale_factor"] = args.factor
    save(args.out, merged, probes, audit, repo, m["revision"], cfg)
    saved = json.loads(gzip.decompress(args.out.read_bytes()))
    parent = json.loads(gzip.decompress(source.read_bytes()))
    if saved["probes"] != parent["probes"] or any(
        saved["splits"][k][: len(v)] != v for k, v in parent["splits"].items()
    ):
        raise ValueError("Existing records changed")
    for size in (1, args.factor):
        test = replace(cfg, dpo=cfg.dpo * size, rm=cfg.rm * size, rl=cfg.rl * size)
        records, _, _ = load(args.out, repo, m["revision"], test)
        print(
            size,
            {
                k: (len(g), sum(v.agrees is False for v in g))
                for k, g in records.items()
            },
        )
    print("SHA256", hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
