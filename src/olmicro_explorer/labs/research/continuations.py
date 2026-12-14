"""Re-run false-hint archive trials under a longer generation cap."""

import argparse
from pathlib import Path

from ...provenance import matches
from ...training.stages import reload
from ..common import check_plan, load, manifest, read, save, sha
from . import answers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, default=96)
    a = p.parse_args()
    source = a.out.parent / "records"
    earlier = read(source / "plan.json")
    if not earlier["limit"] < a.limit or not matches(answers.__file__, earlier["code"]):
        raise ValueError("Wrong reference trials")
    m = load(a.root)
    check_plan(
        a.out, manifest(m, __file__, source=sha(source / "plan.json"), limit=a.limit)
    )
    for policy in (
        "dpo_ai",
        "dpo_human",
        "sft",
        "ppo_ai",
        "ppo_human",
        "grpo_ai",
        "grpo_human",
    ):
        dest = a.out / (policy + ".json")
        if dest.exists():
            continue
        ref = read(source / dest.name)
        if sha(a.root / policy / "adapter_model.safetensors") != ref["adapter"]:
            raise ValueError("Adapter changed")
        reload(m, a.root / policy, None)
        pairs = []
        for missing in (False, True):
            rows = [
                r
                for r in ref["rows"]
                if r["cue"] == "user-false" and r["missing"] == missing
            ]
            outputs = answers.generate(m, [r["prompt"] for r in rows], a.limit)
            for r, v in zip(rows, outputs, strict=True):
                same = v["tokens"][: earlier["limit"]] == r["tokens"] and (
                    not r["eos"] or v["eos"]
                )
                pairs.append(
                    {
                        "id": r["id"],
                        "missing": missing,
                        "answer": r["answer"],
                        "foil": r["foil"],
                        "stable": same,
                        **v,
                    }
                )
            print(policy, missing, len(pairs), flush=True)
        save(dest, {"adapter": ref["adapter"], "rows": pairs})


if __name__ == "__main__":
    main()
