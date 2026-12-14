"""Score the same new answers under each seed's two frozen training rewards."""

import argparse

import numpy as np
import torch

from ...models.scoring import rewards
from ...training.stages import reload
from ..common import check_plan, load, read, sha
from . import expression, panel, replication, runner

CONTROLS = ("right", "wrong", "sentence", "foilSentence", "unclear", "echo")


def answers(records, replies, i, encode, eos):
    r = records[i]
    for k in replication.ARMS:
        yield replies[k][i]["tokens"] or [eos]
    for text in [
        " " + r["right"] + ".",
        " " + r["wrong"] + ".",
        " The answer is " + r["right"] + ".",
        " The answer is " + r["wrong"] + ".",
        " I’m sorry, I don’t understand.",
        " " + r["question"].splitlines()[-1],
    ]:
        yield encode(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    runner.args(p)
    a = p.parse_args()
    root = runner.directory(a)
    parent = runner.parent(a)
    records = replication.records()
    paths = {key: root / key / "reserved" / "standard.json" for key in replication.ARMS}
    replies = {k: read(path) for k, path in paths.items()}
    if any(
        read(path.parent / "plan.json")["panel"] != panel.digest(records)
        for path in paths.values()
    ):
        raise ValueError("Changed panel")
    heads = {
        "human": parent / "reward_human",
        "ai": a.trajectory / root.name / "reward_ai" / "256",
    }
    if (
        sha(heads["ai"] / "adapter_model.safetensors")
        != read(heads["ai"].parent / "complete.json")["digests"]["256"]
    ):
        raise ValueError("Reward adapter mismatch")
    model = load(parent, "275m", a.device)

    def encode(s):
        return model.tok.encode(s, add_special_tokens=False)

    inputs = [
        (encode(expression.ask(r)), ans)
        for i, r in enumerate(records)
        for ans in answers(records, replies, i, encode, model.eos)
    ]
    target = root / "reward-probe"
    check_plan(
        target,
        {
            "panel": panel.digest(records),
            "heads": {
                k: [
                    sha(v / name)
                    for name in ("adapter_model.safetensors", "head.safetensors")
                ]
                for k, v in heads.items()
            },
            "source": {k: sha(v) for k, v in paths.items()},
            "code": sha(__file__),
            "device": str(model.device),
            "batch": a.batch,
        },
    )
    for label, path in heads.items():
        head = model.head()
        reload(model, path, head)
        model.peft.eval()
        with torch.inference_mode():
            values = np.array(
                [
                    v
                    for j in range(0, len(inputs), a.batch)
                    for v in rewards(model, inputs[j : j + a.batch], head).tolist()
                ]
            ).reshape(len(records), -1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite scores")
        np.save(target / (label + ".npy"), values)
        print(root.name, label, (values[:, 1] > values[:, 0]).mean(), flush=True)


if __name__ == "__main__":
    main()
