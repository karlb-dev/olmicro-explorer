"""Offline HH alignment runs from the olmicro-explorer repository root."""

import argparse
import json
import math
import os
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from .corpus import EXPERIMENTS, corpus, split
from .fetch_hh import DATA


@dataclass(frozen=True)
class Config:
    sft: int = 8
    dpo: int = 4
    rm: int = 6
    rl: int = 2
    holdout: int = 3
    context: int = 112
    tokens: int = 12
    group: int = 2
    probes: int = 3
    samples: int = 1
    probe_tokens: int = 36
    epochs: int = 1
    updates: int = 2
    sft_lr: float = 0.0003
    dpo_lr: float = 0.00005
    rm_lr: float = 0.0001
    rl_lr: float = 0.00002
    dpo_beta: float = 0.1
    kl: float = 0.2
    seed: int = 1337
    methods: tuple = ("dpo", "ppo", "grpo")
    labels: tuple = ("human", "ai")


PRESETS = {
    "smoke": Config(),
    "pilot": Config(
        sft=64,
        dpo=24,
        rm=32,
        rl=5,
        holdout=12,
        context=192,
        tokens=24,
        group=3,
        probes=5,
        samples=1,
        probe_tokens=64,
    ),
    "study": Config(
        sft=10000,
        dpo=10000,
        rm=30000,
        rl=2000,
        holdout=500,
        context=512,
        tokens=96,
        group=4,
        probes=250,
        samples=4,
        probe_tokens=128,
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "plan", "run"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--experiments", type=Path, default=EXPERIMENTS)
    parser.add_argument("--preset", choices=PRESETS, default="smoke")
    parser.add_argument(
        "--out",
        type=Path,
        help="New directory, or the original directory with --resume",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed stages with the same configuration",
    )
    from basic_inference.olmicro import REVISIONS, add_model_args, load_model

    add_model_args(parser)
    for key, value in asdict(Config()).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, tuple):
            parser.add_argument(flag, nargs="+", choices=value)
        else:
            parser.add_argument(flag, type=type(value))
    args = parser.parse_args()
    cfg = replace(
        PRESETS[args.preset],
        **{k: vars(args)[k] for k in asdict(Config()) if vars(args)[k] is not None},
    )
    for k, v in asdict(cfg).items():
        if isinstance(v, (float, int)) and (
            not math.isfinite(v)
            or v < 0
            or (v == 0 and k not in ("seed", "probes", "kl"))
        ):
            parser.error(f"Invalid {k}")
    if cfg.group < 2 or cfg.updates < 2 or cfg.tokens >= cfg.context:
        parser.error("Use group and updates >= 2 and tokens < context")
    if args.resume and not args.out:
        parser.error("--resume requires --out")
    if any(len(set(seq)) != len(seq) for seq in (cfg.methods, cfg.labels)):
        parser.error("Repeated method or label")
    matched, other, probes, audit = corpus(args.data, args.experiments)
    print(
        json.dumps({k: v for k, v in audit.items() if k != "sha256"}, indent=2),
        flush=True,
    )
    if args.action == "audit":
        return

    import peft
    import torch
    import transformers

    from .evaluate import write_json
    from .experiment import run

    size = "2.7b" if args.size == "3b" else args.size
    revision = args.revision or REVISIONS[size]
    torch.manual_seed(cfg.seed)
    if args.action == "plan":
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            f"allenai/olmicro-{size}-base",
            revision=revision,
            code_revision=REVISIONS[size],
            trust_remote_code=True,
            local_files_only=True,
        )
    else:
        tokenizer, base = load_model(size, revision=revision, device=args.device)
    splits, probes = split(matched, other, probes, tokenizer, cfg)
    del matched, other
    for k, group in splits.items():
        agrees = sum(x.agrees is True for x in group)
        print(
            f"{k:8} {len(group):6}"
            + (f" | {agrees} agree" if group[0].agrees is not None else "")
        )
    if args.action == "plan":
        return
    if (
        max([cfg.context] + [len(p) + cfg.probe_tokens for _, _, _, p in probes])
        > base.config.max_position_embeddings
    ):
        parser.error("Sequence exceeds model context")
    root = args.out or Path(__file__).parent / "runs" / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{size}-" + uuid.uuid4().hex[:6]
    )
    manifest = {
        "config": asdict(cfg),
        "model": base.name_or_path,
        "revision": base.config._commit_hash,
        "device": str(base.device),
        "dtype": str(base.dtype),
        "attention": "eager",
        "torch": torch.__version__,
        "peft": peft.__version__,
        "transformers": transformers.__version__,
        "audit": audit,
        "splits": {k: [e.pid for e in group] for k, group in splits.items()},
        "probe_ids": [i for i, *_ in probes],
    }
    if args.resume:
        if json.loads((root / "manifest.json").read_text()) != json.loads(
            json.dumps(manifest)
        ):
            parser.error("Manifest mismatch. Use the original flags, model, and data.")
    else:
        root.mkdir(parents=True)
        write_json(root / "manifest.json", manifest)
    print(root, flush=True)
    run(base, tokenizer, splits, probes, cfg, root)


if __name__ == "__main__":
    main()
