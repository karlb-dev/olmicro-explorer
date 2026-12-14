"""Validate frozen measurements, calculate paired contrasts and write an offline explorer."""

import sys
from pathlib import Path

import numpy as np

from ...provenance import matches
from ...runtime.speaker import MODELS, STUDIES
from ...runtime.store import read, sha
from ..decisions.report import page
from ..transfer.jobs import load
from ..transfer.report import save_csv
from . import (
    analysis,
    duel,
    longform,
    measure,
    patch,
    roles,
    route,
    titles,
    triad,
    written,
)
from . import design as d

MODULES = {
    "matrix": measure,
    "roles": roles,
    "written": written,
    "patch": patch,
    "duel": duel,
    "triad": triad,
    "titles": titles,
    "longform": longform,
    "route": route,
}


def expected(name):
    rows = d.records()
    module = MODULES[name]
    if name == "roles":
        rows = d.records(seed=906586, tag="N")
    if name == "duel":
        rows = d.records(seed=975412, tag="D")
    if name in ("triad", "titles"):
        rows = d.records(n=triad.N, seed=31911, tag="G")
    if name == "route":
        rows = d.records(n=route.N, seed=344264, tag="R")
    return rows[: getattr(module, "N", len(rows))], [
        list(c) for c in getattr(module, "CELLS", d.CELLS)
    ]


def verify(name, obj, revision, weights):
    m = obj["meta"]
    module = MODULES[name]
    rows, cells = expected(name)
    n = len(rows) * len(cells)
    if (
        not matches(module.__file__, m["study"])
        or not matches(d.__file__, m["design"])
        or not matches(measure.__file__, m["common"])
        or m["weights"] != weights
        or m["revision"] != revision
        or m["rows"] != rows
        or m["cells"] != cells
        or set(obj["results"]) != set(getattr(module, "ARMS", d.ARMS))
    ):
        raise ValueError(f"Incomplete or incompatible {name}")
    tests = []
    if name == "triad":
        tests = [list(triad.quiz(c)) for c in triad.QUIZ] + [
            list(triad.binary(c)) for c in triad.BINARY
        ]
        if not matches(roles.__file__, m["roles"]) or tests != m["quizzes"]:
            raise ValueError("Quiz mismatch")
    if name == "titles":
        tests = [list(titles.quiz(c)) for c in triad.QUIZ]
        if not matches(triad.__file__, m["triad"]) or tests != m["quizzes"]:
            raise ValueError("Title quiz mismatch")
    if len(m["sequences"]) != n + len(tests) or len(m["texts"]) != n:
        raise ValueError("Prompt count")
    for i, r in enumerate(rows):
        seq = m["sequences"][i * len(cells) : (i + 1) * len(cells)]
        if name in ("matrix", "written", "patch", "longform"):
            texts = [
                d.render(
                    r, *c, mode="free" if name in ("written", "longform") else "menu"
                )
                for c in cells
            ]
            d.validate(seq, cells)
        elif name == "duel":
            texts = [duel.render(r, c) for c in cells]
            duel.validate(seq)
        else:
            texts = [module.render(r, i, c) for c in cells]
            if name in ("triad", "titles"):
                triad.validate(seq)
        if texts != m["texts"][i * len(cells) : (i + 1) * len(cells)]:
            raise ValueError("Mismatched prompts")
    if name == "written" and (
        m["prefixed"] != [t + " The answer is" for t in m["texts"]]
        or len(m["fillseq"]) != n
    ):
        raise ValueError("Unexpected value prompt")
    for data in obj["results"].values():

        def check(values, count, data=data):
            x = np.array(values)
            if (
                x.shape != (count, 19)
                or not np.isfinite(x).all()
                or not np.allclose(x[:, :3].sum(1), 1, atol=1e-5)
                or not np.allclose(x[:, :3] * x[:, 3:4], np.exp(x[:, 6:9]), atol=1e-5)
            ):
                raise ValueError(f"Invalid {name} probabilities")
            if any(
                str(int(j)) not in data["dictionary"] for j in np.unique(x[:, 9:14])
            ):
                raise ValueError("Missing top token")

        if name in ("patch", "route"):
            keys = {
                "clean",
                "prefix10",
                "all10",
                *[f"lens{i}" for i in range(1, 31)],
                *[k + str(i) for k in patch.REGIONS for i in patch.DEPTHS],
            }
            if name == "route":
                if not matches(roles.__file__, m["roles"]) or m["tests"] != {
                    str(k): v for k, v in route.TESTS.items()
                }:
                    raise ValueError("Invalid interventions")
                keys = {
                    "clean",
                    *[
                        k + str(i)
                        for i, regions in route.TESTS.items()
                        for k in regions
                    ],
                }
            if set(data["trace"]) != keys:
                raise ValueError("Missing intervention")
            for x in data["trace"].values():
                check(x, n)
            continue
        if name == "longform":
            if (
                not matches(written.__file__, m["written"])
                or m["limit"] != longform.LIMIT
            ):
                raise ValueError("Unexpected decoder")
        else:
            check(data["scores"], n)
        if tests:
            check(data["checks"], len(tests))
        if name in ("written", "longform") and (
            len(data["replies"]) != n
            or any(
                len(r["ids"]) != len(r["steps"])
                or not 0 < len(r["ids"]) <= module.LIMIT
                or any(len(s) != 11 or abs(s[0] - s[6]) > 1e-5 for s in r["steps"])
                for r in data["replies"]
            )
        ):
            raise ValueError("Incomplete generations")


def compact(values):
    return [
        [int(v) if j == 4 or 9 <= j < 14 else round(v, 7) for j, v in enumerate(r)]
        for r in values
    ]


def build(root):
    folder = root / "speaker"
    manifest = read(root / "manifest.json")
    size = next(k for k, v in MODELS.items() if manifest["model"].endswith("/" + v))
    paths = {k: folder / (k + ".json.gz") for k in STUDIES[size]}
    if not all(p.is_file() for p in paths.values()):
        return []
    weights = {
        k: sha(root / k / "adapter_model.safetensors") for k in d.ARMS if k != "base"
    }
    summary = {
        "size": size,
        "weights": weights,
        "revision": manifest["revision"],
        "sources": {},
        "resamples": 10000,
    }
    bundle = {"summary": summary}
    output = []
    for name, path in paths.items():
        obj = load(path)
        verify(name, obj, manifest["revision"], weights)
        m = obj["meta"]
        results = obj["results"]
        summary["sources"][name] = {
            **{
                k: m[k]
                for k in (
                    "device",
                    "dtype",
                    "study",
                    "common",
                    "design",
                    "batch",
                    "cells",
                )
            },
            "sha256": sha(path),
            "n": len(m["rows"]),
        }
        study = {
            k: m[k]
            for k in (
                "rows",
                "cells",
                "texts",
                "quizzes",
                "depths",
                "regions",
                "locations",
                "tests",
            )
            if k in m
        }
        if name in ("patch", "route"):
            z = {
                a: analysis.trace_metrics(r["trace"], len(m["rows"]), name == "route")
                for a, r in results.items()
            }
            for r in results.values():
                r["trace"] = {k: compact(v) for k, v in r["trace"].items()}
        else:
            study["pairs"] = analysis.comparisons(name, m["cells"])
            if name == "longform":
                matrix = load(paths["matrix"])
                if matrix["meta"]["rows"][: len(m["rows"])] != m["rows"]:
                    raise ValueError("Menu and generation records differ")
                indices = [matrix["meta"]["cells"].index(c) for c in m["cells"]]
                for arm, values in results.items():
                    scores = matrix["results"][arm]["scores"]
                    by_row = np.array(scores).reshape(
                        len(matrix["meta"]["rows"]), -1, 19
                    )
                    values["menu"] = (
                        by_row[: len(m["rows"]), indices, :].reshape(-1, 19).tolist()
                    )
            z = analysis.summarize(name, m["rows"], m["cells"], study["pairs"], results)
            for r in results.values():
                if "scores" in r:
                    r["scores"] = compact(r["scores"])
                if "checks" in r:
                    r["checks"] = compact(r["checks"])
                for reply in r.get("replies", []):
                    reply["steps"] = [
                        [
                            int(x) if 1 <= j <= 5 else round(x, 7)
                            for j, x in enumerate(s)
                        ]
                        for s in reply["steps"]
                    ]
        for arm, stats in z.items():
            for group, effects in (
                [("trace", stats)]
                if name in ("patch", "route")
                else [
                    ("paired", stats["effects"]),
                    ("change_vs_sft", stats.get("vsSft", {})),
                ]
            ):
                for key, vals in effects.items():
                    est, lo, hi, *means = vals
                    l, r = means or ("", "")
                    output.append(
                        {
                            "task": name,
                            "policy": arm,
                            "comparison": group,
                            "measure": key,
                            "records": len(m["rows"]),
                            "estimate": est,
                            "lower": lo,
                            "upper": hi,
                            "left": l,
                            "right": r,
                        }
                    )
        summary[name] = z
        study["results"] = results
        bundle[name] = study
    save_csv(folder / "speakers.csv", output)
    return page(root, "speakers", bundle)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(build(Path(arg)))
