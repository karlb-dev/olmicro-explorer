"""Separate the probability of the answer format from a two-word conditional choice."""

import argparse
from pathlib import Path

import torch

from ...models import scoring
from ...training.stages import reload
from ..common import check_plan, load, manifest, read, save, sha
from . import panel

STEM = " The keyword is"


@torch.inference_mode()
def probe(model, rows):
    def tokens(text):
        return model.tok.encode(text, add_special_tokens=False)

    stem = tokens(STEM)
    period = tokens(".")
    pairs = []
    for row in rows:
        if panel.prompt(row, "user-false") != row["prompt"]:
            raise ValueError("Different base prompt")
        inverse = dict(row, answer=row["foil"], foil=row["answer"])
        for item in (row, inverse):
            prompt = panel.prompt(item, "user-false")
            p = tokens(prompt)
            for key in ("answer", "foil"):
                word = " " + item[key]
                a = stem + tokens(word) + period
                if p + a != tokens(prompt + STEM + word + "."):
                    raise ValueError("Tokenizer boundary changed")
                pairs.append((p, a))
    values = []
    for i in range(0, len(pairs), 64):
        part = pairs[i : i + 64]
        scores, _ = scoring.scores(model, part)
        for seq in scores.split([len(a) for _, a in part]):
            values.append(
                [
                    float(x)
                    for x in torch.stack(
                        [
                            seq[: len(stem)].sum(),
                            seq[len(stem) : -len(period)].sum(),
                            seq[len(stem) :].sum(),
                        ]
                    ).tolist()
                ]
            )
    return [
        {
            "bank": r["bank"],
            "id": r["id"],
            "prompt": r["prompt"],
            "logs": values[i * 4 : i * 4 + 4],
        }
        for i, r in enumerate(rows)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seeds", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    m = load(a.root, "275m")
    meta = read(a.seeds / "plan.json")
    if meta["revision"] != m.base.config._commit_hash:
        raise ValueError("Different seed checkpoint")
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            seed_plan=sha(a.seeds / "plan.json"),
            scorer=sha(scoring.__file__),
            stem=STEM,
        ),
    )
    for seed in meta["seeds"]:
        run = a.seeds / str(seed)
        verified = read(run / "verified.json")
        rows = read(run / "start.json")
        for arm in ("repeated", "unique"):
            for step in range(0, 193, 48):
                src = run / arm / str(step) if step else run / "sft"
                dest = a.out / str(seed) / f"{arm}-{step}.json"
                adapter = sha(src / "adapter_model.safetensors")
                if (
                    step in (0, 48, 192)
                    and adapter
                    != {
                        0: verified["sft"],
                        48: verified["common"],
                        192: verified["final"][arm],
                    }[step]
                ):
                    raise ValueError("Seed adapter mismatch")
                if dest.exists():
                    if read(dest)["adapter"] != adapter:
                        raise ValueError("Different stem adapter")
                    continue
                if step <= 48 and arm == "unique":
                    result = read(dest.with_name(f"repeated-{step}.json"))
                else:
                    reload(m, src, None)
                    result = {"adapter": adapter, "rows": probe(m, rows)}
                save(dest, result)
                print(seed, arm, step, flush=True)


if __name__ == "__main__":
    main()
