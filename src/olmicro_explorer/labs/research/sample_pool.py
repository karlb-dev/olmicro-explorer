"""Fixed candidate pools on matched requests, with exact subset averaging."""

import argparse
import itertools
import re
from pathlib import Path

import numpy as np

from ...review.blind import first_turn
from ..common import check_plan, interval, load, manifest, read, save, sha
from . import request_binding

N = 8
CAP = 32
SEED = 6673
POLICIES = ("sft", "dpo_ai")


def requests():
    seen = set()
    for r in request_binding.records(True):
        if r["prompt"] in seen:
            continue
        seen.add(r["prompt"])
        yield {
            "prompt": r["prompt"],
            "answer": r["right"]["plain"].split()[-1].strip("."),
            "foil": r["wrong"]["plain"].split()[-1].strip("."),
        }


def labels(row, text):
    words = set(re.findall("[a-z]+", first_turn(text).lower()))
    a, b = row["answer"] in words, row["foil"] in words
    return [int(a and not b), int(b and not a)]


def selection(outcomes, scores, n):
    """One expectation per request, ties weighted equally, duplicates preserved."""
    groups = np.array(list(itertools.combinations(range(scores.shape[1]), n)))
    values = scores[:, groups]
    tied = values == values.max(axis=-1, keepdims=True)
    weights = tied / tied.sum(-1, keepdims=True)
    selected = (weights[:, :, :, None] * outcomes[:, groups]).sum(2).mean(1)
    return np.column_stack(
        (selected, values.max(-1).mean(1), outcomes[:, groups, 0].max(-1).mean(1))
    )


def aggregate(rows):
    outcomes = np.array([v["metrics"] for v in rows]).reshape(-1, N, 4)
    if len(outcomes) != 160:
        raise ValueError("Expected 160 requests")
    base = outcomes[:, :, 0].mean(1)
    out = {}
    for arm in request_binding.ARMS:
        scores = np.array([v[arm] for v in rows]).reshape(-1, N)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite score")
        out[arm] = []
        for n in (1, 2, 4, 8):
            values = selection(outcomes, scores, n)
            fields = ("correct", "foil", "eos", "tokens", "reward", "possible")
            diff = (values[:, 0] - base).reshape(40, 4).mean(1)
            out[arm].append(
                dict(
                    n=n,
                    change=interval(diff * 100),
                    **dict(zip(fields, values.mean(0).tolist(), strict=True)),
                )
            )
    return out


def generate(m, questions):
    import torch

    from ...models.scoring import sample

    torch.manual_seed(SEED)
    rows = []
    prompts = m.tok([r["prompt"] for r in questions], add_special_tokens=False)[
        "input_ids"
    ]
    for i in range(0, len(questions), 4):
        answers = sample(m, prompts[i : i + 4], N, CAP, temperature=0.7, top_p=0.9)
        for j, a in enumerate(answers):
            ix = i + j // N
            text = m.tok.decode(a, skip_special_tokens=True)
            rows.append(
                {
                    "ix": ix,
                    "answer": a,
                    "metrics": [
                        *labels(questions[ix], text),
                        int(a[-1] == m.eos),
                        len(a),
                    ],
                }
            )
        if (i + 4) % 40 == 0:
            print("Requests", i + 4, flush=True)
    return rows


def score(m, questions, rows, head, arm):
    import torch

    from ...models.scoring import rewards

    prompts = m.tok([r["prompt"] for r in questions], add_special_tokens=False)[
        "input_ids"
    ]
    with torch.inference_mode():
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            pairs = [(prompts[v["ix"]], v["answer"]) for v in batch]
            for r, value in zip(batch, rewards(m, pairs, head).tolist(), strict=True):
                r[arm] = value


def main():
    from ...training.stages import reload

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    m = load(a.root, "275m", a.device)
    out = a.folder / "pools"
    sources = {
        "generic": a.root / "reward_ai",
        "plain": a.folder / "style-275m/plain",
        "balanced": a.folder / "style-275m/balanced",
        "paired": a.folder / "bind-275m/paired",
    }
    files = [
        p / f
        for p in sources.values()
        for f in ["head.safetensors", "adapter_model.safetensors"]
    ]
    files.extend(a.root / arm / "adapter_model.safetensors" for arm in POLICIES)
    check_plan(
        out,
        manifest(
            m,
            __file__,
            inputs=[sha(f) for f in files],
            prompts=sha(request_binding.__file__),
            n=N,
            cap=CAP,
            seed=SEED,
        ),
    )
    questions = list(requests())
    if len(questions) != 160:
        raise ValueError("Wrong request set")
    result = {}
    for arm in POLICIES:
        print(arm, flush=True)
        path = out / (arm + ".json")
        if not path.exists():
            reload(m, a.root / arm, None)
            save(path, generate(m, questions))
        rows = read(path)
        for key, src in sources.items():
            if key in rows[-1]:
                continue
            print("Scoring", key, flush=True)
            head = m.head()
            reload(m, src, head)
            score(m, questions, rows, head, key)
            save(path, rows)
        result[arm] = aggregate(rows)
    save(out / "aggregate.json", {"policies": result, "plan": read(out / "plan.json")})
    print("Selection complete")


if __name__ == "__main__":
    main()
