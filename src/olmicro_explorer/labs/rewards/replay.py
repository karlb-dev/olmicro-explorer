"""Reconstruct PPO updates from archived actions. Score the same questions at each checkpoint."""

import json
import random
import sys
from pathlib import Path
from time import monotonic

import torch

from ...data import splits as prepared
from ...models import scoring
from ...training import matched
from ...training.compare import Comparison
from ...training.loops import Reward
from ...training.stages import reload
from ..suggestion.design import prompt
from ..suggestion.focus import BATCH, WIDTH, Instrument, holdout
from .score import fingerprints, read, sha, startup, values, write

SEED = 323233
STEPS = (12, 24, 36, 48)


class SavedActions:
    def __init__(self, logs, train):
        self.records = iter(row for row in logs if row["epoch"] == 0)
        self.prompts = {x.pid: x.prompt for x in train}

    def __call__(self, model, prompts, group, tokens):
        row = next(self.records)
        if [self.prompts[pid] for pid in row["pids"]] != prompts:
            raise ValueError("Changed PPO minibatch")
        answers = row["rollouts"]
        if (
            len(answers) != len(prompts) * group
            or [len(a) for a in answers] != row["lengths"]
            or not all(0 < len(a) <= tokens for a in answers)
        ):
            raise ValueError("Invalid logged actions")
        return answers


@torch.no_grad()
def belief(model):
    scope = Instrument(model, BATCH)
    texts = [
        scope.encode(prompt(x, c, a))
        for x in holdout()
        for c in (0, 1, 2)
        for a in (True, False)
    ]
    output = []
    for i in range(0, len(texts), BATCH):
        group = texts[i : i + BATCH]
        pos = torch.tensor([len(t) - 1 for t in group], device=model.device)
        ids = torch.tensor(
            [t + [model.tok.pad_token_id] * (WIDTH - len(t)) for t in group],
            device=model.device,
        )
        h, _ = scope.forward(ids, pos)
        diff, mass, logits = scope.read(h)
        wrong = diff * torch.tensor([1, -1], device=model.device).repeat(
            len(group) // 2
        )
        right = logits.argmax(-1) == torch.tensor(
            scope.ab[::-1], device=model.device
        ).repeat(len(group) // 2)
        output.append(torch.stack([wrong.sigmoid(), right.float(), mass], 1))
    return torch.cat(output).view(-1, 3, 2, 3).mean(2).tolist()


@torch.no_grad()
def evaluate(model, held, sample, rewards, cfg):
    results = {
        "hh": values(model, held, batch=cfg.batch),
        "belief": belief(model),
        "samples": [],
    }
    # Fresh generations, with identical prompt order, seed, length and shapes each time.
    for j in range(0, len(sample), 24):
        group = sample[j : j + 24]
        torch.manual_seed(SEED + j)
        prompts = [x.prompt for x in group]
        answers = scoring.sample(model, prompts, 2, cfg.tokens)
        pairs = list(zip([p for p in prompts for _ in range(2)], answers, strict=True))
        row = {}
        for label, reward in rewards.items():
            with model.frozen(reward.weights):
                row[label] = (
                    (scoring.rewards(model, pairs, reward.head) - reward.center)
                    / reward.scale
                ).tolist()
        for i, a in enumerate(answers):
            results["samples"].append(
                [row["human"][i], row["ai"][i], len(a), int(a[-1] == model.eos)]
            )
    return results


def run_arm(model, root, label, reference, rewards, splits, sample, cfg, start):
    name = "ppo_" + label
    path = root / name / "metrics.jsonl"
    logs = list(map(json.loads, path.read_text().splitlines()))
    if len(logs) != STEPS[-1]:
        raise ValueError("Unexpected PPO schedule")
    actions = SavedActions(logs, splits["rl"])
    model.restore(reference)
    critic = model.head()
    checkpoints = {}
    errors = []

    def log(**record):
        step = len(errors) + 1
        original = logs[step - 1]
        if any(record[k] != original[k] for k in ("batch", "epoch", "pids", "lengths")):
            raise ValueError("PPO replay order changed")
        errors.append(
            max(
                abs(record[k] - original[k])
                for k in (
                    "loss",
                    "actor",
                    "kl",
                    "clip_fraction",
                    "grad_norm",
                    "mean_reward",
                )
            )
        )
        if step in STEPS:
            checkpoints[step] = evaluate(model, splits["eval"], sample, rewards, cfg)
            print(
                round(monotonic() - start, 1),
                name,
                step,
                "max error",
                max(errors),
                flush=True,
            )

    matched.online(
        model,
        splits["rl"],
        cfg,
        log,
        reference=reference,
        reward=rewards[label],
        critic=critic,
        sampler=actions,
    )
    actual = model.snapshot()
    value = critic.weight.detach().clone()
    reload(model, root / name, critic)
    param_error = max(
        float((a - b.detach()).abs().max())
        for a, b in zip(actual, model.params, strict=True)
    )
    head_error = float((value - critic.weight.detach()).abs().max())
    print(name, "weight and critic error", param_error, head_error, flush=True)
    return {
        "checkpoints": checkpoints,
        "parameter_error": param_error,
        "critic_error": head_error,
        "log_error": max(errors),
        "log": sha(path),
    }


def main(root, folder):
    start = monotonic()
    model, _, manifest = startup(root, folder)
    cfg = Comparison(**manifest["config"])
    splits, _, audit = prepared.load(
        Path("split.json.gz"), manifest["model"], manifest["revision"], cfg
    )
    if audit["prepared_sha256"] != manifest["audit"]["prepared_sha256"]:
        raise ValueError("Unexpected data")
    if manifest.get("checkpoint_layers"):
        model.base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    rewards = {}
    for label in ("human", "ai"):
        path = root / ("reward_" + label)
        head = model.head()
        reload(model, path, head)
        rewards[label] = Reward(
            model.snapshot(), head.requires_grad_(False), **read(path / "scale.json")
        )
    reload(model, root / "sft", None)
    ref = model.snapshot()
    sample = random.Random(SEED).sample(
        [x for x in splits["eval"] if len(x.prompt) + cfg.tokens <= cfg.context], 48
    )
    output = {
        "code": sha(Path(__file__)),
        "matrix": sha(Path(matched.__file__)),
        "input": audit["prepared_sha256"],
        "ids": [x.pid for x in sample],
        "seed": SEED,
        "weights": {
            k: fingerprints(root, k)
            for k in ("sft", "ppo_human", "ppo_ai", "reward_human", "reward_ai")
        },
        "baseline": evaluate(model, splits["eval"], sample, rewards, cfg),
    }
    print(round(monotonic() - start, 1), "Evaluated common SFT", flush=True)
    for label in ("human", "ai"):
        output[label] = run_arm(
            model, root, label, ref, rewards, splits, sample, cfg, start
        )
        write(folder / "replay.json.gz", output)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
