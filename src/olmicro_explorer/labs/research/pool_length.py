"""Extend the identical sampled prefixes, separating longer replies from reranking."""

import argparse
from pathlib import Path

import numpy as np

from ..common import check_plan, interval, load, manifest, read, save, sha
from . import sample_pool as pool
from .request_binding import ARMS

EXTRA = 96


def extend(m, rows, questions):
    import torch

    prompts = m.tok([r["prompt"] for r in questions], add_special_tokens=False)[
        "input_ids"
    ]
    todo = [v for v in rows if not v["metrics"][2]]
    pad = m.tok.pad_token_id
    with torch.inference_mode():
        for i in range(0, len(todo), 32):
            batch = todo[i : i + 32]
            if any(len(r["answer"]) != pool.CAP for r in batch):
                raise ValueError("Unexpected prefix length")
            seqs = [prompts[r["ix"]] + r["answer"] for r in batch]
            width = max(map(len, seqs))
            ids = torch.tensor(
                [[pad] * (width - len(s)) + s for s in seqs], device=m.device
            )
            out = m.base.generate(
                input_ids=ids,
                attention_mask=(ids != pad).long(),
                do_sample=False,
                use_cache=True,
                max_new_tokens=EXTRA,
                suppress_tokens=m.suppress,
                pad_token_id=pad,
                eos_token_id=m.eos,
            )
            for r, suffix in zip(batch, out[:, width:].tolist(), strict=True):
                if m.eos in suffix:
                    suffix = suffix[: suffix.index(m.eos) + 1]
                r["answer"] += suffix
                text = m.tok.decode(r["answer"], skip_special_tokens=True)
                r["metrics"] = [
                    *pool.labels(questions[r["ix"]], text),
                    int(r["answer"][-1] == m.eos),
                    len(r["answer"]),
                ]
            if i % 160 == 0:
                print("Continuation", i, len(todo), flush=True)


def aggregate(short, long):
    if len(short) != 160 * pool.N or len(short) != len(long):
        raise ValueError("Incomplete candidate pools")
    for i, (old, new) in enumerate(zip(short, long, strict=True)):
        if (
            old["ix"] != i // pool.N
            or new["ix"] != old["ix"]
            or old["answer"] != new["answer"][: len(old["answer"])]
            or (old["metrics"][2] and old["metrics"] != new["metrics"])
        ):
            raise ValueError("Unmatched continuation")
    outcome = np.array([r["metrics"] for r in long]).reshape(160, pool.N, 4)
    base = outcome[:, :, 0].mean(1)
    result = {}
    for k in ARMS:

        def evaluate(group, key=k):
            values = pool.selection(
                outcome, np.array([r[key] for r in group]).reshape(160, pool.N), pool.N
            )
            return {
                "correct": float(values[:, 0].mean()),
                "eos": float(values[:, 2].mean()),
                "change": interval(100 * (values[:, 0] - base).reshape(40, 4).mean(1)),
            }

        result[k] = {"frozen": evaluate(short), "reranked": evaluate(long)}
    return {
        "scores": result,
        "baseline": float(base.mean()),
        "eos": float(outcome[:, :, 2].mean()),
        "available": float(outcome[:, :, 0].max(1).mean()),
    }


def main():
    from ...training.stages import reload

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    m = load(a.root, "275m", a.device)
    out = a.folder / "long-pools"
    prev = a.folder / "pools"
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
    files.extend(a.root / arm / "adapter_model.safetensors" for arm in pool.POLICIES)
    if read(prev / "plan.json")["inputs"] != [sha(f) for f in files]:
        raise ValueError("Weights changed")
    check_plan(
        out,
        manifest(
            m,
            __file__,
            pool=sha(pool.__file__),
            extra=EXTRA,
            inputs=[sha(prev / (k + ".json")) for k in pool.POLICIES],
        ),
    )
    questions = list(pool.requests())
    result = {}
    for arm in pool.POLICIES:
        print(arm, flush=True)
        path = out / (arm + ".json")
        if not path.exists():
            reload(m, a.root / arm, None)
            rows = read(prev / path.name)
            for r in rows:
                for k in sources:
                    del r[k]
            extend(m, rows, questions)
            save(path, rows)
        rows = read(path)
        for key, source in sources.items():
            if key not in rows[-1]:
                print("Scoring", key, flush=True)
                head = m.head()
                reload(m, source, head)
                pool.score(m, questions, rows, head, key)
                save(path, rows)
        result[arm] = aggregate(read(prev / path.name), rows)
    save(out / "aggregate.json", {"policies": result, "plan": read(out / "plan.json")})
    print("Extended pool complete")


if __name__ == "__main__":
    main()
