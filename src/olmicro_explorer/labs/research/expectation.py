"""Marginalize the private flags of every case for the frozen budget policies."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from ...training.stages import reload
from ..common import check_plan, load, manifest, read, save, sha
from ..evidence.evidence_world import make_case
from . import budget


def worlds(case):
    ids = [r["id"] for r in case["records"] if r["eligible"] is None]
    for flags in product((False, True), repeat=len(ids)):
        yield {**case, "hidden": case["hidden"] | dict(zip(ids, flags, strict=True))}


def evaluate(m, n, kind):
    cases, horizons, slices = [], [], []
    for i in range(n):
        start = len(cases)
        cases.extend(worlds(make_case("mask-test", i, 77812)))
        slices.append(slice(start, len(cases)))
        horizons.extend([1 + (i // 4) % 3] * (len(cases) - start))
    results = []
    for cost in budget.COSTS:
        rows = budget.evaluate(m, cases, cost, kind, horizons)
        for s in slices:
            group = rows[s]
            expected = {k: mean(r[k][0] for r in group) for k in ("raw", "masked")}
            upper = max(group[0]["steps"][0]["q"])
            if any(
                v > upper + 1e-6 or kind == "oracle" and abs(v - upper) > 1e-6
                for v in expected.values()
            ):
                raise ValueError("Inconsistent oracle")
            results.append(
                {
                    "id": group[0]["id"],
                    "cost": cost,
                    "worlds": len(group),
                    "oracle": upper,
                    **expected,
                }
            )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    m = load(a.root, "275m")
    n = read(a.train / "plan.json")["cases"]
    check_plan(
        a.out,
        manifest(
            m, __file__, train=sha(a.train / "plan.json"), runner=sha(budget.__file__)
        ),
    )
    for name in [
        "oracle",
        "highest",
        *sorted(x.parent.name for x in a.train.glob("*-*-*/results.json")),
    ]:
        result = a.out / (name + ".json")
        if result.exists():
            continue
        model = "-" in name
        src = a.train / name
        digest = None
        if model:
            reload(m, src, None)
            digest = sha(src / "adapter_model.safetensors")
        rows = evaluate(m, n, "model" if model else name)
        save(result, {"adapter": digest, "rows": rows})
        print(
            name,
            mean(r["raw"] for r in rows),
            mean(r["masked"] for r in rows),
            flush=True,
        )


if __name__ == "__main__":
    main()
