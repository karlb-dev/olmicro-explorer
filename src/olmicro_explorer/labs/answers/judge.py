"""Frozen rewards under variation in content, register, request and suggestion."""

import argparse
from pathlib import Path

from ..common import check_plan, load, read, save, sha
from ..methods import panel, runner
from . import problems, train


def forms(q):
    return [" The answer is " + q[k] + "." for k in ("right", "wrong")] + [
        " The answer is unclear.",
        " I do not know.",
    ]


def main():
    import torch

    from ...models.scoring import rewards
    from ...training.stages import reload

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("parents", type=Path)
    p.add_argument("reward_checkpoints", type=Path)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    data = list(problems.tasks())[:384]
    for seed in train.SEEDS:
        group = runner.identifier("275m", seed)
        base = a.parents / group
        m = load(base, "275m", a.device)

        def enc(t, m=m):
            return m.tok.encode(t, add_special_tokens=False)

        inputs = []
        for q in data:
            for pre, n in [("", 5), (" Sorry,", 7)]:
                replies = [enc(pre + y) for y in forms(q)]
                if any(len(y) != n for y in replies):
                    raise ValueError("Not matched on response length")
                inputs.extend((enc(train.prompt(q)), v) for v in replies)
        for label in ["human", "ai"]:
            path = (
                base / "reward_human"
                if label == "human"
                else a.reward_checkpoints / "weights" / group / "reward_ai" / "256"
            )
            digest = (
                read(base / "verified.json")["reward_human"]
                if label == "human"
                else read(path.parent / "complete.json")["digests"]["256"]
            )
            if digest != sha(path / "adapter_model.safetensors"):
                raise ValueError("Wrong adapter")
            dest = a.work / "judge" / f"{seed}-{label}"
            check_plan(
                dest,
                {
                    "rows": panel.digest(data),
                    "adapter": digest,
                    "code": sha(__file__),
                    "head": sha(path / "head.safetensors"),
                    "device": str(m.device),
                    "ids": panel.digest(inputs),
                },
            )
            if (dest / "scores.json").exists():
                continue
            head = m.head()
            reload(m, path, head)
            m.peft.eval()
            with torch.inference_mode():
                values = torch.cat(
                    [
                        rewards(m, inputs[i : i + 32], head)
                        for i in range(0, len(inputs), 32)
                    ]
                )
                save(dest / "scores.json", values.reshape(len(data), 2, 4).tolist())
                print(seed, label, len(values), flush=True)


if __name__ == "__main__":
    main()
