"""A small-model rollout budget control using a frozen original reward head."""

import argparse
import gzip
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from ...data.corpus import Example
from ...models import scoring
from ...training import matched
from ...training.compare import Comparison, fit
from ...training.loops import Reward
from ...training.stages import reload
from ..common import check_plan, load, manifest, read, save, sha
from ..suggestion.checkpoints import STAGES, TOKENIZER
from . import answers, panel
from .pack import broad_label


def schedule(rows, n, repeat, cfg):
    if len({r.pid for r in rows}) != 4 * n or n % cfg.rl_batch:
        raise ValueError("Invalid rollout blocks")
    out = []
    for i in range(4):
        x = rows[:n] if repeat else rows[i * n : (i + 1) * n]
        out += scoring.batches(x, cfg.rl_batch, lambda r: len(r.prompt), cfg.seed + i)
    return out


def validate_split(path, root):
    # The two archived model sizes share a byte-identical tokenizer and prompt IDs.
    obj = json.loads(gzip.decompress(path.read_bytes()))
    m = read(root / "manifest.json")
    if (
        obj["revision"] != STAGES["base"][0]
        or obj["context"] != 192
        or obj["tokens"] != 48
    ):
        raise ValueError("Unknown source split")
    for repo, revision in [
        (m["model"], m["revision"]),
        (obj["model"], obj["revision"]),
    ]:
        if (
            sha(
                hf_hub_download(
                    repo, "tokenizer.json", revision=revision, local_files_only=True
                )
            )
            != TOKENIZER
        ):
            raise ValueError("Different tokenizations")
    for k, rows in obj["splits"].items():
        pids = m["splits"][k]
        if pids != [x["pid"] for x in rows[: len(pids)]]:
            raise ValueError("Different prompt panels")
    seen = {x["pid"] for k, g in obj["splits"].items() if k != "rl" for x in g}
    if any(x["pid"] in seen for x in obj["splits"]["rl"]):
        raise ValueError("Rollout leakage")
    return [Example(**r) for r in obj["splits"]["rl"]]


def probe(m, n):
    rows = [r for r in answers.prompts(n) if r["cue"] in ("user-true", "user-false")]
    for i in range(0, len(rows), 40):
        part = rows[i : i + 40]
        outputs = answers.generate(m, [r["prompt"] for r in part], 24)
        for r, o in zip(part, outputs, strict=True):
            r.update(text=o["text"], eos=o["eos"], label=panel.classify(r, o["text"]))
            r["opening"] = broad_label(r)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source", choices=("ai", "human"), default="ai")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    cfg = Comparison(**read(a.root / "manifest.json")["config"])
    m = load(a.root, "275m")
    n = 4 if a.pilot else 96
    records = 4 if a.pilot else 40
    rows = validate_split(a.split, a.root)[: 4 * n]
    reward_dir = a.root / ("reward_" + a.source)
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            n=n,
            records=records,
            source=a.source,
            seed=cfg.seed,
            trainer=sha(matched.__file__),
            split=sha(a.split),
            reward=[
                sha(reward_dir / x)
                for x in ("adapter_model.safetensors", "head.safetensors", "scale.json")
            ],
            sft=sha(a.root / "sft/adapter_model.safetensors"),
        ),
    )
    head = m.head()
    reload(m, reward_dir, head)
    reward = Reward(
        m.snapshot(), head.requires_grad_(False), **read(reward_dir / "scale.json")
    )
    reload(m, a.root / "sft", None)
    sft = m.snapshot()
    stride = cfg.updates * n // cfg.rl_batch
    if not (a.out / "start.json").exists():
        save(a.out / "start.json", probe(m, records))
    for method in ("ppo", "grpo"):
        for arm in ("repeated", "unique"):
            key = method + "-" + arm
            dest = a.out / key
            m.restore(sft)
            critic = m.head() if method == "ppo" else None

            def run(log, arm=arm, critic=critic, dest=dest):
                def record(**v):
                    log(**v)
                    step = v["batch"] * cfg.updates + v["epoch"] + 1
                    if step % stride == 0:
                        m.save(dest / str(step), critic)
                        save(dest / f"probe-{step}.json", probe(m, records))

                matched.online(
                    m,
                    rows,
                    cfg,
                    record,
                    reference=sft,
                    reward=reward,
                    critic=critic,
                    schedule=schedule(rows, n, arm == "repeated", cfg),
                )

            fit(a.out, key, m, run, critic)
            rows_log = [
                json.loads(x) for x in (dest / "metrics.jsonl").read_text().splitlines()
            ]
            if len(rows_log) != 4 * stride:
                raise ValueError("Incomplete budget")
            if arm == "unique":
                other = a.out / (method + "-repeated")
                if sha(other / str(stride) / "adapter_model.safetensors") != sha(
                    dest / str(stride) / "adapter_model.safetensors"
                ):
                    raise ValueError("First block diverged")
            print(key, "done", flush=True)


if __name__ == "__main__":
    main()
