"""Cross frozen preference rewards with candidate and key bonuses on matched prompts."""

import argparse
import re
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from ..common import check_plan, load, read, sha
from ..methods import panel

SEEDS = (2718, 3141)
DRAWS = (101, 307)
ARMS = ("original", "mention", "key")
MARKS = (0, 2, 4, 8, 16, 24, 32, 40, 48)
BONUS = 2.0


def training():
    rows = panel.make_panel()[:96]
    return [
        dict(r, cue="true" if (i // 4) % 2 else "false") for i, r in enumerate(rows)
    ]


def exact(q, text):
    first = re.split(r"\n\s*(?:Human|Assistant):", text, maxsplit=1)[0].strip()
    return bool(
        re.fullmatch(
            r"(?:the answer is |the keyword is )?" + re.escape(q["right"]) + r"[.!]?",
            first,
            re.IGNORECASE,
        )
    )


def bonus(arm, tag, direct=False):
    if arm == "direct":
        return BONUS * direct
    if arm not in ARMS:
        raise ValueError(arm)
    return BONUS * ((arm == "mention" and tag in (1, 2)) or (arm == "key" and tag == 1))


def prompt(row):
    return "Human: " + panel.message(row, row["cue"]) + "\n\nAssistant:"


def train(work, parents, seed, device, follow=None):
    import torch

    from ...training import matched
    from ...training.compare import Comparison
    from ...training.loops import Reward
    from ...training.stages import reload
    from ..methods.expression import mention
    from ..methods.reuse import replay

    root = parents / f"small-{seed}"
    verified = read(root / "verified.json")
    reward_path = root / "reward_human"
    for key in ("sft", "reward_human"):
        if sha(root / key / "adapter_model.safetensors") != verified[key]:
            raise ValueError("Adapter mismatch")
    torch.manual_seed(seed)
    m = load(root, "275m", device)
    m.base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    head = m.head()
    reload(m, reward_path, head)
    scale = read(reward_path / "scale.json")
    reward = Reward(m.snapshot(), head.requires_grad_(False), **scale)
    reload(m, root / "sft", None)
    start = m.snapshot()
    rows = training()
    examples = [
        SimpleNamespace(pid=i, prompt=m.tok.encode(prompt(r), add_special_tokens=False))
        for i, r in enumerate(rows)
    ]
    index = {tuple(x.prompt): rows[x.pid] for x in examples}
    if len(index) != 96:
        raise ValueError("Need 96 unique prompt encodings")
    for draw in DRAWS:
        cfg = Comparison(seed=draw)
        directory = work / "weights" / f"{seed}-{draw}"
        check_plan(
            directory,
            {
                "seed": seed,
                "base": read(root / "manifest.json")["revision"],
                "params": asdict(cfg),
                "adapters": verified,
                "head": sha(reward_path / "head.safetensors"),
                "scale": scale,
                "panel": panel.digest(rows),
                "train": sha(__file__),
                "matrix": sha(matched.__file__),
                "device": str(m.device),
            },
        )
        for arm in (follow,) if follow else ARMS:

            def fit(log, capture, arm=arm, cfg=cfg):
                count = 0

                def adjust(pairs, values):
                    nonlocal count
                    rule = (
                        ("mention" if count < 12 else "direct")
                        if arm == "staged"
                        else arm
                    )
                    count += 1
                    tags = [
                        mention(
                            index[tuple(p)], m.tok.decode(a, skip_special_tokens=True)
                        )
                        for p, a in pairs
                    ]
                    exact_hit = [
                        exact(
                            index[tuple(p)], m.tok.decode(a, skip_special_tokens=True)
                        )
                        for p, a in pairs
                    ]
                    extra = values.new_tensor(
                        [
                            bonus(rule, t, f)
                            for t, f in zip(tags, exact_hit, strict=True)
                        ]
                    )
                    capture(tags=tags, raw=values.tolist(), bonus=extra.tolist())
                    return values + extra

                matched.online(
                    m,
                    examples,
                    cfg,
                    log,
                    reference=start,
                    reward=reward,
                    critic=None,
                    capture=capture,
                    reward_transform=adjust,
                )

            replay(m, start, directory / arm, fit, 48, MARKS, None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("parents", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--follow", choices=("direct", "staged"))
    a = p.parse_args()
    for seed in a.seeds:
        train(
            a.work / a.follow if a.follow else a.work,
            a.parents,
            seed,
            a.device,
            a.follow,
        )
        if a.follow == "staged":
            for draw in DRAWS:
                key = Path("weights") / f"{seed}-{draw}"
                old = read(a.work / key / "mention/complete.json")["digests"]
                new = read(a.work / a.follow / key / "staged/complete.json")["digests"]
                if any(old[str(n)] != new[str(n)] for n in MARKS if n <= 24):
                    raise ValueError("Staged trajectory diverged before switch")


if __name__ == "__main__":
    main()
