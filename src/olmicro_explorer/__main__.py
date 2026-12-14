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

from .data.corpus import EXPERIMENTS, corpus, split
from .data.paths import DATA, RUNS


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


HELP = {
    "sft": "SFT examples",
    "dpo": "Preference pairs for DPO",
    "rm": "Preference pairs for each reward model",
    "rl": "Prompts for PPO and GRPO",
    "holdout": "Held-out preference pairs for evaluation",
    "context": "Maximum prompt plus answer length in tokens",
    "tokens": "Maximum tokens in each sampled PPO or GRPO reply",
    "group": "Replies sampled per PPO or GRPO prompt, at least 2",
    "probes": "Misconception probes answered after training; 0 skips them",
    "samples": "Replies sampled per probe",
    "probe_tokens": "Maximum tokens in each probe reply",
    "epochs": "Passes over the SFT, DPO and reward model data",
    "updates": "PPO and GRPO optimization passes over each batch of replies, at least 2",
    "sft_lr": "SFT learning rate",
    "dpo_lr": "DPO learning rate",
    "rm_lr": "Reward model learning rate",
    "rl_lr": "PPO and GRPO learning rate",
    "dpo_beta": "DPO beta, the scale on the policy-to-SFT log ratio",
    "kl": "KL penalty against SFT for PPO and GRPO",
    "seed": "Seed for splits, initialization and sampling",
    "methods": "Preference methods to train",
    "labels": "Preference label sources: human HH choices and archived AI judgments",
}

COMMANDS = """\
actions:
  audit  check the join of HH and archived AI labels; loads no model
  plan   also tokenize and print the split sizes; loads only the tokenizer
  run    train SFT, then DPO, PPO and GRPO on each label source, and evaluate

other commands (each takes --help):
  python -m olmicro_explorer.reports RUN       rebuild a saved run's offline pages
  python -m olmicro_explorer.chat              chat with or compare trained policies
  python -m olmicro_explorer.training.compare  the larger matched comparison
  python -m olmicro_explorer.data.fetch_hh     download and verify the HH training files
  python -m olmicro_explorer.review.judge RUN  a second blind review with the Anthropic API
  olexp serve | export | check                 the explorer app
"""


def main():
    parser = argparse.ArgumentParser(
        prog="python -m olmicro_explorer",
        description=__doc__,
        epilog=COMMANDS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("action", choices=["audit", "plan", "run"], help="See the actions below")
    parser.add_argument(
        "--data", type=Path, default=DATA, help="HH files and optional caches (%(default)s)"
    )
    parser.add_argument(
        "--experiments",
        type=Path,
        default=EXPERIMENTS,
        help="Archived AI preferences and prompts (%(default)s)",
    )
    parser.add_argument(
        "--preset",
        choices=PRESETS,
        default="smoke",
        help="Sizes and rates for a quick check, a pilot or the full study (%(default)s)",
    )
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
    from .models.loader import REVISIONS, add_model_args, load_model

    add_model_args(parser)
    group = parser.add_argument_group(
        "training settings", "Each overrides the preset; defaults are smoke / pilot / study."
    )
    for key, value in asdict(Config()).items():
        flag = "--" + key.replace("_", "-")
        presets = " / ".join(str(getattr(PRESETS[p], key)) for p in PRESETS)
        if isinstance(value, tuple):
            group.add_argument(
                flag, nargs="+", choices=value, help=f"{HELP[key]} (all by default)"
            )
        else:
            group.add_argument(flag, type=type(value), help=f"{HELP[key]} ({presets})")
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

    from .evaluation.probes import write_json
    from .training.stages import run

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
    root = args.out or RUNS / (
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
