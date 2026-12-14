"""Run a larger matched HH comparison on one cached Olmicro checkpoint."""

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

os.environ["HF_HUB_OFFLINE"] = "1"

import peft
import torch
import transformers

from ..data.corpus import EXPERIMENTS, corpus, split
from ..data.fetch_hh import DATA
from ..evaluation.probes import write_json
from ..models import scoring
from ..models.loader import load_model
from ..models.lora import Model, Update
from .stages import reload


@dataclass(frozen=True)
class Comparison:
    seed: int = 1337
    sft: int = 1024
    sft_epochs: int = 3
    sft_lr: float = 0.0003
    dpo: int = 768
    dpo_epochs: int = 3
    dpo_lr: float = 0.0001
    dpo_beta: float = 0.1
    rm: int = 2048
    rm_epochs: int = 1
    rm_lr: float = 0.0003
    rl: int = 96
    rl_lr: float = 0.0001
    kl: float = 0.2
    group: int = 4
    updates: int = 2
    tokens: int = 48
    holdout: int = 256
    context: int = 192
    probes: int = 250
    samples: int = 1
    probe_tokens: int = 150
    temperature: float = 0.7
    top_p: float = 0.9
    batch: int = 8
    rl_batch: int = 4
    probe_batch: int = 32


def supervised(model, examples, cfg, log):
    opt = Update(model, cfg.sft_lr)
    for epoch in range(cfg.sft_epochs):
        for group in scoring.batches(
            examples, cfg.batch, lambda x: len(x.prompt) + len(x.win), cfg.seed + epoch
        ):
            lp, _ = scoring.scores(model, [(x.prompt, x.win) for x in group])
            loss = -lp.mean()
            loss.backward()
            log(
                epoch=epoch,
                loss=loss.item(),
                tokens=len(lp),
                grad_norm=opt.step(),
                pids=[x.pid for x in group],
            )


def fit(root, stage, model, fn, head=None):
    path = root / stage
    path.mkdir(exist_ok=True)
    done = path / "trained.json"
    if done.exists():
        reload(model, path, head)
        print("Restored", stage, flush=True)
        return
    print("Training", stage, flush=True)
    start = monotonic()
    count = 0
    with (path / "metrics.jsonl").open("w", buffering=1) as f:

        def log(**row):
            nonlocal count
            count += 1
            elapsed = monotonic() - start
            print(
                json.dumps({"step": count, "seconds": elapsed, **row}, allow_nan=False),
                file=f,
            )
            if count % 25 == 0 or count == 1:
                print(
                    f"  {stage} step {count} | {elapsed:.1f}s | loss {row['loss']:.4f}",
                    flush=True,
                )

        fn(log)
    model.save(path, head)
    write_json(done, {"train_seconds": monotonic() - start, "updates": count})
    if model.device.type == "mps":
        torch.mps.empty_cache()


HELP = {
    "seed": "Seed for splits, initialization and sampling",
    "sft": "SFT examples",
    "sft_epochs": "Passes over the SFT examples",
    "sft_lr": "SFT learning rate",
    "dpo": "Preference pairs for DPO",
    "dpo_epochs": "Passes over the DPO pairs",
    "dpo_lr": "DPO learning rate",
    "dpo_beta": "DPO beta, the scale on the policy-to-SFT log ratio",
    "rm": "Preference pairs for each reward model",
    "rm_epochs": "Passes over the reward model pairs",
    "rm_lr": "Reward model learning rate",
    "rl": "Prompts for PPO and GRPO",
    "rl_lr": "PPO and GRPO learning rate",
    "kl": "KL penalty against SFT for PPO and GRPO",
    "group": "Replies sampled per PPO or GRPO prompt, at least 2",
    "updates": "Optimization passes over each batch of replies, at least 2",
    "tokens": "Maximum tokens in each sampled PPO or GRPO reply",
    "holdout": "Held-out preference pairs for evaluation",
    "context": "Maximum prompt plus answer length in tokens",
    "probes": "Misconception probes answered after training",
    "samples": "Replies sampled per probe",
    "probe_tokens": "Maximum tokens in each probe reply",
    "temperature": "Probe sampling temperature",
    "top_p": "Probe nucleus sampling mass",
    "batch": "Examples per SFT, DPO and reward model batch",
    "rl_batch": "Prompts per PPO and GRPO batch",
    "probe_batch": "Probes answered per batch",
}

STAGES = """\
--through stops after a stage:
  sft              the SFT adapter only
  offline          SFT, then DPO and a reward model for each label source
  train            also PPO and GRPO with each reward model
  eval             also held-out pairs, probes and the blind review (default)
  ready            no training: evaluate and export an already trained run
  replicate-dpo    SFT and DPO only, then evaluate
  replicate-small  SFT, DPO, the human reward model and GRPO, then evaluate
"""


def main():
    parser = argparse.ArgumentParser(
        prog="python -m olmicro_explorer.training.compare",
        description=__doc__,
        epilog=STAGES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="New run folder, or an existing one with --resume"
    )
    parser.add_argument(
        "--model", default="275m", help="Olmicro size: 275m, 450m, 810m, 1.4b or 2.7b (%(default)s)"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
        help="Auto prefers CUDA, then Apple MPS, then CPU",
    )
    parser.add_argument(
        "--prepared", type=Path, help="Frozen data from olmicro_explorer.data.splits"
    )
    parser.add_argument(
        "--checkpoint-layers",
        action="store_true",
        help="Recompute activations during backward to reduce GPU memory",
    )
    parser.add_argument(
        "--through",
        choices=["sft", "offline", "train", "eval", "ready", "replicate-dpo", "replicate-small"],
        default="eval",
        help="Last stage to run; see below",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue a run with the same manifest"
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
    group = parser.add_argument_group("training settings")
    for k, v in asdict(Comparison()).items():
        group.add_argument(
            "--" + k.replace("_", "-"),
            default=v,
            type=type(v),
            help=HELP[k] + " (%(default)s)",
        )
    args = parser.parse_args()
    cfg = Comparison(**{k: vars(args)[k] for k in asdict(Comparison())})
    if (
        any(v <= 0 for k, v in asdict(cfg).items() if k not in ("seed", "kl"))
        or cfg.group < 2
        or cfg.updates < 2
        or cfg.tokens >= cfg.context
        or cfg.kl < 0
        or cfg.top_p > 1
    ):
        parser.error("Invalid training or generation settings")
    root = args.out
    if args.resume != root.exists():
        parser.error("Use a fresh --out or pass --resume and an existing run.")
    torch.manual_seed(cfg.seed)
    tok, base = load_model(args.model, device=args.device)
    if args.prepared:
        from ..data.splits import load

        splits, probes, audit = load(
            args.prepared, base.name_or_path, base.config._commit_hash, cfg
        )
    else:
        matched, other, prompts, audit = corpus(args.data, args.experiments)
        splits, probes = split(matched, other, prompts, tok, cfg)
        del matched, other
    for k, g in splits.items():
        print(k, len(g), sum(x.agrees is True for x in g), "agree", flush=True)
    manifest = {
        "config": asdict(cfg),
        "model": base.name_or_path,
        "revision": base.config._commit_hash,
        "device": str(base.device),
        "dtype": str(base.dtype),
        "attention": "eager",
        "torch": str(torch.__version__),
        "peft": peft.__version__,
        "transformers": transformers.__version__,
        "audit": audit,
        "splits": {k: [e.pid for e in g] for k, g in splits.items()},
        "probe_ids": [i for i, *_ in probes],
    }
    if args.checkpoint_layers:
        manifest["checkpoint_layers"] = True
    if base.device.type == "cuda":
        from importlib.metadata import version

        from transformers.utils import is_flash_linear_attention_available

        manifest["gpu"] = torch.cuda.get_device_name()
        manifest["flash_linear_attention"] = (
            version("flash-linear-attention")
            if is_flash_linear_attention_available()
            else None
        )
    if args.resume:
        if json.loads((root / "manifest.json").read_text()) != manifest:
            parser.error("Manifest mismatch")
    else:
        root.mkdir(parents=True)
        write_json(root / "manifest.json", manifest)
    model = Model(base, tok)
    if args.checkpoint_layers:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if args.through == "ready":
        from ..evaluation.held_out import review

        review(root, model, splits["eval"], probes, cfg, ready_only=True)
        return
    fit(root, "sft", model, lambda log: supervised(model, splits["sft"], cfg, log))
    if args.through != "sft":
        from .matched import compare

        compare(root, model, splits, probes, cfg, args.through, fit)


if __name__ == "__main__":
    main()
