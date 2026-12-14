"""Apply frozen reward fits to first replies without exposing judge or policy labels."""

import argparse
import hashlib
import json
from pathlib import Path

from ..common import check_plan, load, manifest, read, save, sha
from . import audit


def identifier(prompt, text):
    return hashlib.sha256(json.dumps([prompt, text]).encode()).hexdigest()


def candidates(groups):
    items = {}
    for group in groups.values():
        for v in group.values():
            pair = [v["prompt"], v["text"]]
            items[identifier(*pair)] = pair
    return dict(sorted(items.items()))


def score(a):
    import torch

    from ...models import scoring
    from ...training.stages import reload

    items = read(a.inputs)
    if not items or any(identifier(*pair) != key for key, pair in items.items()):
        raise ValueError("Unknown candidates")
    m = load(a.root)
    fits = read(a.fits / "plan.json")
    if fits["revision"] != m.base.config._commit_hash:
        raise ValueError("Different reward checkpoint")
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            fits=sha(a.fits / "plan.json"),
            candidates=sha(a.inputs),
            count=len(items),
            batch=a.batch,
        ),
    )

    def encode(s):
        return m.tok.encode(s, add_special_tokens=False)

    rows = [
        (key, encode(q), (encode(" " + reply) if reply else []) + [m.eos])
        for key, (q, reply) in items.items()
    ]
    groups = scoring.batches(rows, a.batch, lambda r: len(r[1]) + len(r[2]))
    for stage in sorted(a.fits.glob("*/scores.json")):
        fit = read(stage)
        folder = stage.parent
        path = a.out / (folder.name + ".json")
        adapter = sha(folder / "adapter_model.safetensors")
        head_hash = sha(folder / "head.safetensors")
        if (adapter, head_hash) != (fit["adapter"], fit["head"]):
            raise ValueError("Changed model")
        if path.is_file():
            if read(path)["fit"] != sha(stage):
                raise ValueError("Score source changed")
            continue
        head = m.head()
        reload(m, folder, head)
        values = {}
        with torch.inference_mode():
            for group in groups:
                z = scoring.rewards(m, [(p, reply) for _, p, reply in group], head)
                for (key, _, _), v in zip(group, z.tolist(), strict=True):
                    values[key] = v
        save(path, {"fit": sha(stage), "scores": values})
        print(folder.name, len(values), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(dest="mode", required=True)
    prep = tasks.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("inputs", type=Path)
    run = tasks.add_parser("score")
    for k in ("root", "fits", "inputs", "out"):
        run.add_argument(k, type=Path)
    run.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    if a.mode == "prepare":
        save(a.inputs, candidates(audit.probe_rows(a.root)))
    else:
        score(a)


if __name__ == "__main__":
    main()
