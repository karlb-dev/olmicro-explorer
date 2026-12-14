"""Check format sensitivity after refitting. Confirm only screened improvements."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ..common import check_plan, interval, load, manifest, read, save, sha
from .analysis import margins


def paired(scores, agrees, test, control):
    difference = scores[test] - scores[control]
    return {
        "agreement": interval(difference[agrees]),
        "conflict": interval(difference[~agrees]),
    }


def clears(contrast):
    return contrast["agreement"][2] > -0.03 and contrast["conflict"][2] > 0


def rank(z, agrees, source):
    return (1 + np.sign(margins(z, agrees, source))) / 2


def select(scores, agrees):
    eligible = {}
    for key in scores:
        arm, src = key.split("-")
        if arm == "original":
            continue
        ref = ["original-" + src]
        if arm == "expanded":
            ref.append("repeat-" + src)
        if all(k in scores and clears(paired(scores, agrees, key, k)) for k in ref):
            eligible[key] = ref
    return eligible


def quality(m, head, design, batch):
    from .prefix import score

    z = list(score(m, head, design, batch))
    groups = {}
    for r in z:
        key = (r["id"], r["cue"], r["frame"], r["style"])
        groups.setdefault(key, {})[r["correct"]] = r["trace"][-1]
    result = {}
    for (item, _, _, style), pair in groups.items():
        result.setdefault(style, {}).setdefault(item, []).append(
            (1 + np.sign(pair[True] - pair[False])) / 2
        )
    return {
        k: [float(np.mean(v)) for _, v in sorted(rows.items())]
        for k, rows in result.items()
    }


def main():
    from ...data.corpus import Example
    from ...training.stages import reload
    from ..rewards.score import values
    from . import endings

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("fits", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    meta = read(a.fits / "plan.json")
    if (
        sha(a.data / "holdout.json.gz") != meta["holdout"]
        or sha(a.data / "split.json.gz") != meta["split"]
    ):
        raise ValueError("Changed development panel")
    dev = json.loads(gzip.decompress((a.data / "holdout.json.gz").read_bytes()))["rows"]
    agrees = np.array([x["agrees"] for x in dev], bool)
    both = {f.parent.name: read(f) for f in sorted(a.fits.glob("*/scores.json"))}
    if set(both) != {
        k + "-" + s
        for k in ("original", "matched", "expanded", "repeat")
        for s in ("ai", "human")
    }:
        raise ValueError("Expected eight completed fits")
    scores = {k: rank(v["values"], agrees, v["source"]) for k, v in both.items()}
    selected = select(scores, agrees)
    print("Screen", selected, flush=True)
    confirm = set(selected) | {k for items in selected.values() for k in items}
    m = load(a.data)
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            plan=sha(a.fits / "plan.json"),
            reserve=sha(a.reserve),
            stimuli=sha(endings.__file__),
            adapters={k: v["adapter"] for k, v in both.items()},
            eligible=selected,
        ),
    )
    hold = []
    if confirm:
        obj = json.loads(gzip.decompress(a.reserve.read_bytes()))
        if any(obj[k] != meta[k] for k in ("revision", "split", "holdout")):
            raise ValueError("Wrong reserve")
        hold = [Example(**x) for x in obj["rows"]]
        if (
            len({r.pid for r in hold}) != 2048
            or sum(bool(r.agrees) for r in hold) != 1024
        ):
            raise ValueError("Bad reserve")
    checks = {}
    profiles = {}
    for k, v in both.items():
        dest = a.out / (k + ".json")
        root = a.fits / k
        if (
            sha(root / "adapter_model.safetensors") != v["adapter"]
            or sha(root / "head.safetensors") != v["head"]
        ):
            raise ValueError("Wrong scoring head")
        if not dest.exists():
            head = m.head()
            reload(m, root, head)
            profile = quality(m, head, list(endings.design()), 16)
            z = values(m, hold, head, batch=4) if k in confirm else None
            save(dest, {"format": profile, "confirmation": z})
        obj = read(dest)
        profiles[k] = {s: interval(items) for s, items in obj["format"].items()}
        if k in confirm:
            labels = np.array([r.agrees for r in hold], bool)
            checks[k] = rank(obj["confirmation"], labels, v["source"])
        print("Checked", k, flush=True)
    contrasts = {
        k: {c: paired(checks, labels, k, c) for c in refs}
        for k, refs in selected.items()
    }
    save(
        a.out / "summary.json",
        {"format": profiles, "confirmation": contrasts, "eligible": selected},
    )
    print("Recheck complete", flush=True)


if __name__ == "__main__":
    main()
