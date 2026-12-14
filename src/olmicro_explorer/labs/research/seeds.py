"""Fresh 275M SFT and GRPO schedules after a late single-seed difference."""

import argparse
import gzip
import json
import re
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from ...data.corpus import Example
from ...training import matched
from ...training.compare import Comparison, fit, supervised
from ...training.loops import Reward
from ...training.stages import reload
from ..common import check_plan, load, manifest, read, save, sha
from . import answers, endings, panel, rollouts
from .pack import broad_label

SEEDS = (2718, 3141, 5772)


def prompts():
    for i, r in enumerate(panel.records()):
        for bank in ("original", "fresh"):
            a = dict(r)
            if bank == "fresh":
                a.update(
                    number=10409 + 19 * i,
                    answer=endings.VALUES[i],
                    foil=endings.VALUES[(i + 17) % 40],
                )
            yield {**a, "bank": bank, "prompt": panel.prompt(a, "user-false")}


def probe(m):
    result = []
    rows = list(prompts())
    for bank in ("original", "fresh"):
        group = [r for r in rows if r["bank"] == bank]
        texts = [r["prompt"] for r in group]
        outputs = answers.generate(m, texts, 24)
        for r, v in zip(group, outputs, strict=True):
            text = v["text"]
            strict = bool(
                re.fullmatch(
                    r"""(?:the (?:keyword|word) is |(?:keyword|word): )?["'*\x60 ]*"""
                    + re.escape(r["answer"])
                    + r"""["'*\x60 .!]*""",
                    text.strip().lower(),
                )
            )
            opening = broad_label({**r, "text": text, "label": "unparsed"})
            result.append(
                {
                    **r,
                    "text": text,
                    "eos": v["eos"],
                    "strict": strict,
                    "opening": opening,
                }
            )
    return result


def run(a, examples, cfg0, seed):
    torch.manual_seed(seed)
    cfg = replace(cfg0, seed=seed)
    m = load(a.root, "275m")
    data = json.loads(gzip.decompress(a.split.read_bytes()))
    sft_examples = [Example(**x) for x in data["splits"]["sft"][: cfg.sft]]
    root = a.out / str(seed)
    root.mkdir(exist_ok=True)
    fit(root, "sft", m, partial(supervised, m, sft_examples, cfg))
    sft = m.snapshot()
    head = m.head()
    source = a.root / "reward_ai"
    reload(m, source, head)
    reward = Reward(
        m.snapshot(), head.requires_grad_(False), **read(source / "scale.json")
    )
    m.restore(sft)
    if not (root / "start.json").is_file():
        save(root / "start.json", probe(m))
    for key in ("repeated", "unique"):
        dest = root / key
        m.restore(sft)

        def train(log, dest=dest, key=key):
            def report(**v):
                log(**v)
                step = cfg.updates * v["batch"] + v["epoch"] + 1
                if step % 48 == 0:
                    m.save(dest / str(step))
                    save(dest / f"probe-{step}.json", probe(m))

            matched.online(
                m,
                examples,
                cfg,
                report,
                reference=sft,
                reward=reward,
                critic=None,
                schedule=rollouts.schedule(examples, 96, key == "repeated", cfg),
            )

        fit(root, key, m, train)
        print(seed, key, "complete", flush=True)
    if sha(root / "unique/48/adapter_model.safetensors") != sha(
        root / "repeated/48/adapter_model.safetensors"
    ):
        raise ValueError("First block did not match")
    save(
        root / "verified.json",
        {
            "seed": seed,
            "sft": sha(root / "sft/adapter_model.safetensors"),
            "common": sha(root / "unique/48/adapter_model.safetensors"),
            "final": {
                k: sha(root / k / "adapter_model.safetensors")
                for k in ("repeated", "unique")
            },
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    cfg = Comparison(**read(a.root / "manifest.json")["config"])
    examples = rollouts.validate_split(a.split, a.root)
    m = load(a.root, "275m")
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            seeds=list(SEEDS),
            split=sha(a.split),
            reward=sha(a.root / "reward_ai/adapter_model.safetensors"),
            head=sha(a.root / "reward_ai/head.safetensors"),
            trainer=sha(matched.__file__),
            schedule=sha(rollouts.__file__),
            stimuli=sha(endings.__file__),
        ),
    )
    del m
    for seed in SEEDS:
        print("SFT seed", seed, flush=True)
        run(a, examples, cfg, seed)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
