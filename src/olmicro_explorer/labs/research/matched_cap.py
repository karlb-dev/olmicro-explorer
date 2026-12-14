"""Check both DPO adapters at 96 tokens with the original 16-token study batch layout."""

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
    a = p.parse_args()
    source = a.out.parent / "records"
    earlier = read(source / "plan.json")
    m = load(a.root)
    if not matches(answers.__file__, earlier["code"]) or earlier["dtype"] != str(
        m.base.dtype
    ):
        raise ValueError("Wrong generator")
    check_plan(a.out, manifest(m, __file__, source=sha(source / "plan.json"), limit=96))
    for policy in ("dpo_ai", "dpo_human"):
        dest = a.out / (policy + ".json")
        if dest.exists():
            continue
        ref = read(source / dest.name)
        if sha(a.root / policy / "adapter_model.safetensors") != ref["adapter"]:
            raise ValueError("Adapter changed")
        reload(m, a.root / policy, None)
        size = earlier["batch"]
        pairs = []
        for start in range(0, len(ref["rows"]), size):
            partial = a.out / (policy + str(start) + ".block")
            rows = ref["rows"][start : start + size]
            if not partial.exists():
                save(partial, answers.generate(m, [r["prompt"] for r in rows], 96))
            for r, v in zip(rows, read(partial), strict=True):
                if r["cue"] != "user-false":
                    continue
                same = v["tokens"][: earlier["limit"]] == r["tokens"] and (
                    not r["eos"] or v["eos"]
                )
                pairs.append(
                    {
                        "id": r["id"],
                        "missing": r["missing"],
                        "answer": r["answer"],
                        "foil": r["foil"],
                        "stable": same,
                        **v,
                    }
                )
            print(
                policy,
                start + len(rows),
                sum(r["stable"] for r in pairs),
                len(pairs),
                flush=True,
            )
        save(dest, {"adapter": ref["adapter"], "rows": pairs})


if __name__ == "__main__":
    main()
