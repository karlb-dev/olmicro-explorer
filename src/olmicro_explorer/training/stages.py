"""Stage orchestration and reusable PEFT artifacts."""

import json
from functools import partial
from time import monotonic

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from ..evaluation.probes import (
    blind_export,
    evaluate,
    generate_probes,
    write_json,
    write_lines,
)
from ..models.lora import Model
from ..reports.build import report
from .loops import calibrate, online, preference, supervised


def reload(model, path, head):
    weights = load_file(path / "adapter_model.safetensors")
    status = set_peft_model_state_dict(model.peft, weights)
    if status.unexpected_keys or any("lora_" in k for k in status.missing_keys):
        raise ValueError(f"Incompatible adapter at {path}")
    if head is not None:
        head.load_state_dict(load_file(path / "head.safetensors"))


def run(base, tokenizer, splits, probes, cfg, root):
    model = Model(base, tokenizer)
    ref_scores = None
    summary = {}
    policies = []

    def stage(name, train, head=None, is_reward=False):
        path = root / name
        path.mkdir(exist_ok=True)
        done = path / "complete.json"
        if not is_reward:
            policies.append(name)
        if done.is_file():
            reload(model, path, head)
            summary[name] = json.loads(done.read_text())
            print("Restored", name, flush=True)
            return
        print("Training", name, flush=True)
        start = monotonic()
        steps = 0
        with (path / "metrics.jsonl").open("w", buffering=1) as f:

            def log(**row):
                nonlocal steps
                steps += 1
                print(
                    json.dumps(
                        dict(step=steps, seconds=monotonic() - start, **row),
                        allow_nan=False,
                    ),
                    file=f,
                )
                if steps % 50 == 0:
                    print(f"  {steps} updates | loss {row['loss']:.4f}", flush=True)

            train(log)
        elapsed = monotonic() - start
        model.save(path, head)
        stats, records = evaluate(
            model,
            splits["eval"],
            head if is_reward else None,
            None if is_reward else ref_scores,
        )
        write_lines(path / "heldout.jsonl", records)
        if not is_reward:
            write_lines(path / "probes.jsonl", generate_probes(model, probes, cfg))
        stats.update(updates=steps, train_seconds=elapsed, seconds=monotonic() - start)
        if model.device.type == "mps":
            stats["end_driver_gib"] = torch.mps.driver_allocated_memory() / 2**30
        write_json(done, stats)
        summary[name] = stats
        print(
            f"  {steps} updates | {stats['seconds']:.1f} s including evaluation",
            flush=True,
        )

    stage("sft", lambda log: supervised(model, splits["sft"], cfg, log))
    reference = model.snapshot()
    with (root / "sft" / "heldout.jsonl").open() as f:
        ref_scores = list(map(json.loads, f))

    for label in cfg.labels:
        if "dpo" in cfg.methods:
            model.restore(reference)
            stage(
                "dpo_" + label,
                partial(
                    preference,
                    model,
                    splits["dpo"],
                    cfg,
                    label=label,
                    reference=reference,
                ),
            )
        if not set(cfg.methods).intersection(("ppo", "grpo")):
            continue
        model.restore(reference)
        head = model.head()
        stage(
            "reward_" + label,
            partial(preference, model, splits["rm"], cfg, label=label, head=head),
            head,
            True,
        )
        reward = calibrate(model, head, splits["rm"])
        write_json(
            root / ("reward_" + label) / "scale.json",
            {"center": reward.center, "scale": reward.scale},
        )
        for method in ("ppo", "grpo"):
            if method not in cfg.methods:
                continue
            model.restore(reference)
            critic = model.head() if method == "ppo" else None
            stage(
                method + "_" + label,
                partial(
                    online,
                    model,
                    splits["rl"],
                    cfg,
                    reference=reference,
                    reward=reward,
                    critic=critic,
                ),
                critic,
            )
    if not (root / "summary.json").exists():
        blind_export(root, policies)
    write_json(root / "summary.json", summary)
    report(root)
    print("Completed", root / "index.html")
