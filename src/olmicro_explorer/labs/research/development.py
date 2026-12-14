"""Compare identical answer trials through pretraining and localized LoRA restoration."""

import argparse
import gc
from pathlib import Path

from safetensors.torch import load_file

from ..common import check_plan, load, manifest, read, save, sha
from ..suggestion.checkpoints import STAGES
from ..transfer import swaps
from . import answers, panel


def arms():
    for name in STAGES:
        yield name, name, None, None, None
    for name in ("dpo_ai", "dpo_human"):
        for start, proj in ((10, "qv"), (0, "qv"), (25, "qv"), (10, "q"), (10, "v")):
            yield f"{name}-{start + 1}-{proj}", "base", name, start, proj


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--only", nargs="+", choices=[a[0] for a in arms()])
    a = p.parse_args()
    parents = {
        k: a.root / k / "adapter_model.safetensors"
        for k in ("sft", "dpo_ai", "dpo_human")
    }
    prev = None
    m = None
    for key, stage, src, start, proj in arms():
        if a.only and key not in a.only:
            continue
        path = a.out / (key + ".json")
        if prev != stage:
            del m
            gc.collect()
            m = load(a.root if stage == "base" else None, revision=STAGES[stage][0])
            if m.base.config._commit_hash != STAGES[stage][0]:
                raise ValueError("Wrong revision")
            prev = stage
            meta = manifest(
                m,
                __file__,
                n=a.n,
                batch=a.batch,
                limit=16,
                parents={k: sha(v) for k, v in parents.items()},
                stages={k: v[0] for k, v in STAGES.items()},
                answers=sha(answers.__file__),
                panel=sha(panel.__file__),
                swaps=sha(swaps.__file__),
            )
            meta["revision"] = STAGES["base"][0]
            check_plan(a.out, meta)
        if path.exists():
            if read(path)["revision"] != STAGES[stage][0]:
                raise ValueError("Incompatible stage")
            continue
        if src:
            swaps.apply(
                m,
                swaps.mix(
                    load_file(parents[src]),
                    load_file(parents["sft"]),
                    range(start, start + 5),
                    proj,
                ),
            )
        print(key, flush=True)
        rows = answers.records(m, a.n, a.batch, 16)
        save(
            path,
            {
                "revision": STAGES[stage][0],
                "name": key,
                "from": src,
                "start": start,
                "projection": proj,
                "rows": rows,
            },
        )


if __name__ == "__main__":
    main()
