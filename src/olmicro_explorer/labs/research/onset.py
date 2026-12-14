"""Repeat the identical speaker swaps on the three untuned 2.7B checkpoints."""

import argparse
import gc
from pathlib import Path

from ...provenance import matches
from ..common import check_plan, load, manifest, read, save, sha
from ..suggestion.checkpoints import STAGES
from . import path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    cfg = read(a.source / "plan.json")
    if not matches(path.__file__, cfg["code"]) or cfg["revision"] != STAGES["base"][0]:
        raise ValueError("Mismatched source")
    inputs = {frame: a.source / f"dpo_ai-{frame}.json" for frame in ("direct", "named")}
    for stage, (revision, _) in STAGES.items():
        m = load(None, revision=revision)
        meta = manifest(
            m,
            __file__,
            stages={k: v[0] for k, v in STAGES.items()},
            path=cfg["code"],
            batch=cfg["batch"],
            n=cfg["n"],
            inputs={k: sha(f) for k, f in inputs.items()},
        )
        if meta["revision"] != revision:
            raise ValueError("Wrong revision")
        meta["revision"] = STAGES["base"][0]
        check_plan(a.out, meta)
        codes = [m.tok.encode(" " + t, add_special_tokens=False)[0] for t in "ABC"]
        for frame, f in inputs.items():
            dest = a.out / f"{stage}-{frame}.json"
            if dest.exists():
                continue
            rows = read(f)["rows"]
            for start in range(0, len(rows), cfg["batch"]):
                part = rows[start : start + cfg["batch"]]
                seq = m.tok(
                    [t for r in part for t in r["prompts"]], add_special_tokens=False
                )["input_ids"]
                loc = [r["sites"] for r in part for _ in range(3)]
                for i, s in enumerate(seq):
                    if i % 3 != 2 and m.tok.decode([s[loc[i][1]]]).strip() not in (
                        "think",
                        "thinks",
                    ):
                        raise ValueError("Verb alignment changed")
                z = path.replay(
                    m,
                    seq,
                    loc,
                    [
                        [codes[r["map"].index(k)] for k in range(3)]
                        for r in part
                        for _ in range(3)
                    ],
                )
                for i, r in enumerate(part):
                    r["scores"] = {k: v[3 * i : 3 * i + 3] for k, v in z.items()}
                print(stage, frame, start + len(part), flush=True)
            save(
                dest,
                {"frame": frame, "policy": stage, "revision": revision, "rows": rows},
            )
        del m
        gc.collect()


if __name__ == "__main__":
    main()
