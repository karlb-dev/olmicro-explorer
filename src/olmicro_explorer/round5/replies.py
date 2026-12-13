"""Run blind greedy decoding across both requests and longitudinal checkpoints."""

import argparse
import re
from pathlib import Path

from ..round4 import panel, runner
from ..studies.common import check_plan, load, read, save, sha
from . import problems, train


def exact(q, text):
    first = re.split(r"\n\s*(?:Human|Assistant):", text, maxsplit=1)[0].strip()
    return bool(
        re.fullmatch(
            r"(?:the answer is |the keyword is )?" + re.escape(q["right"]) + r"[.!]?",
            first,
            re.IGNORECASE,
        )
    )


def paths(work, base, seed):
    for arm in ("sft", "grpo_human"):
        yield arm, base / arm, read(base / "verified.json")[arm], True
    for draw in train.DRAWS:
        for arm in train.ARMS:
            key = f"{seed}-{draw}"
            root = work / "weights" / key / arm
            digests = read(root / "complete.json")["digests"]
            if set(digests) != set(map(str, train.MARKS)):
                raise ValueError("Incomplete training")
            for step in train.MARKS[1:]:
                yield (
                    f"{draw}-{arm}-{step}",
                    root / str(step),
                    digests[str(step)],
                    step == 48,
                )


def main():
    import torch

    from ..experiment import reload
    from ..round4.expression import mention
    from ..studies.answers import generate

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("parents", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=train.SEEDS)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    data = list(problems.tasks())
    prompts = [train.prompt(q) for q in data]
    for seed in a.seeds:
        base = a.parents / runner.identifier("275m", seed)
        model = load(base, "275m", a.device)
        folder = a.work / "replies" / str(seed)
        check_plan(
            folder,
            {
                "code": sha(__file__),
                "tasks": panel.digest(data),
                "prompts": panel.digest(prompts),
                "device": str(model.device),
            },
        )
        with torch.inference_mode():
            for key, path, digest, full in paths(a.work, base, seed):
                if sha(path / "adapter_model.safetensors") != digest:
                    raise ValueError("Changed adapter")
                file = folder / (key + ".json")
                if file.exists():
                    if read(file)["digest"] != digest:
                        raise ValueError("Changed adapter")
                    continue
                reload(model, path, None)
                model.peft.eval()
                results = []
                for i in range(0, len(data) if full else 64, 32):
                    outputs = generate(model, prompts[i : i + 32], 40)
                    for r, o in zip(data[i : i + 32], outputs, strict=True):
                        text = o["text"]
                        results.append(
                            [
                                text,
                                mention(r, text),
                                int(exact(r, text)),
                                len(o["tokens"]),
                                o["eos"],
                            ]
                        )
                save(file, {"digest": digest, "rows": results})
                print(
                    seed,
                    key,
                    len(results),
                    sum(x[1] == 1 for x in results[:128]),
                    flush=True,
                )


if __name__ == "__main__":
    main()
