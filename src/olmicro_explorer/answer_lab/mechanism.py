"""Matched request switches with frozen heads, word-selected heads and dictionaries."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..experiment import reload
from ..mechanics.instrument import Instrument
from ..method_lab import panel, runner
from ..studies.common import check_plan, load, read, save, sha
from . import features, patch, problems
from .train import ARMS, SEEDS

FORMATS = ("word", "menu")
RESTARTS = (209, 811)


def menu_heads(group, policy):
    measurements = (
        Path(__file__).resolve().parents[3] / "runsets/results/method_lab.json.gz"
    )
    study = json.loads(gzip.decompress(measurements.read_bytes()))
    return study["cells"][group][policy if policy == "dpo_ai" else "sft"]["circuit"][
        "order"
    ][:3]


def capture(scope, rows, fmt, variant="same"):
    trial = patch.Trial(scope, rows, fmt, variant)
    baseline = trial.run(capture=True)
    return trial, baseline


def screen(scope, dev):
    x, base = capture(scope, dev, "word")
    opposite, _ = capture(scope, dev, "word", "opposite")
    swap = np.arange(x.n) ^ 1
    arr = []
    for j in range(x.heads):
        arr.append(
            [
                (x.run(heads=[j], source=src.cache["heads"][swap]) - base)[:, 0]
                for src in (x, opposite)
            ]
        )
    values = np.array(arr).mean(2)
    order = np.argsort(-(values[:, 0] - values[:, 1]), kind="stable")
    return {"block": x.site, "order": order.tolist(), "dev": values.tolist()}


def dictionaries(scope, train, dev, fmt, out):
    train_x = capture(scope, train, fmt)[0].cache["resid"]
    dev_x = capture(scope, dev, fmt)[0].cache["resid"]
    result = {}
    for seed in RESTARTS:
        path = out / f"{fmt}-{seed}.npz"
        if not path.exists():
            w = torch.enable_grad()(features.fit)(
                (train_x, dev_x), seed, "cuda" if scope.device.type == "cuda" else "cpu"
            )
            np.savez_compressed(path, **w)
            save(path.with_suffix(".json"), {"sha": sha(path)})
        if read(path.with_suffix(".json"))["sha"] != sha(path):
            raise ValueError("Changed dictionary")
        result[seed] = dict(np.load(path))
    return result


def test(scope, rows, fmt, heads, weights, dest):
    start = time.monotonic()
    x, before = capture(scope, rows, fmt)
    opposite, _ = capture(scope, rows, fmt, "opposite")
    swap = np.arange(len(before)) ^ 1
    other = patch.partner_indices(rows)
    sources = {
        "same": x.cache["heads"][swap],
        "opposite": opposite.cache["heads"][swap],
        "unrelated": x.cache["heads"][other],
    }
    if fmt == "menu":
        flip, _ = capture(scope, rows, fmt, "flip")
        sources["flip"] = flip.cache["heads"][swap]
    outputs = {"base": before}
    for name, subset in [("prior", heads["prior"]), ("selected", heads["order"][:3])]:
        for k, v in sources.items():
            outputs[f"{name}_{k}"] = x.run(heads=subset, source=v)
    for name, subset in [
        ("control", heads["order"][-3:]),
        ("complement", heads["order"][3:]),
        ("allHeads", heads["order"]),
    ]:
        outputs[name] = x.run(heads=subset, source=sources["same"])
    identity = x.run(heads=heads["order"], source=x.cache["heads"])
    if np.max(np.abs(identity - before)) > 1e-5:
        raise ValueError("Identity patch changed score")
    state = x.cache["resid"]
    changes = {
        "full": state[swap] - state,
        "otherState": state[other] - state,
        "oppositeState": opposite.cache["resid"][swap] - state,
    }
    details = {}
    for source in FORMATS:
        for i, seed in enumerate(RESTARTS):
            projections, info = features.project(state, weights[source][seed])
            details[f"{source}{i}"] = info
            for k, value in projections.items():
                if not i or k == "local":
                    changes[f"{source}_{k}" + ("_restart" if i else "")] = value
    changes.update(features.matched(changes))
    for k, shift in changes.items():
        outputs[k] = x.run(shift=shift)
    if not all(np.isfinite(arr).all() for arr in outputs.values()):
        raise ValueError("Invalid probabilities")
    # Both requests are included. The competitor after a switch is the recipient's correct response.
    save(
        dest,
        {
            "block": x.block,
            "other": (other[::2] // 2).tolist(),
            "codes": details,
            "sizes": {
                k: np.linalg.norm(v, axis=1).tolist() for k, v in changes.items()
            },
            "out": {k: v.tolist() for k, v in outputs.items()},
        },
    )
    print(dest.parent.name, dest.name, round(time.monotonic() - start, 1), flush=True)


def run(scope, group, policy, work, digest, scale):
    rows = problems.pairs(scale)
    out = work / "mechanisms" / group / policy
    prior = menu_heads(group, policy)
    check_plan(
        out,
        {
            "input": digest,
            "panel": panel.digest(rows),
            "prior": prior,
            "batch": scope.batch,
            "device": str(scope.device),
            "code": [
                sha(f)
                for f in [
                    __file__,
                    patch.__file__,
                    features.__file__,
                    problems.__file__,
                ]
            ],
        },
    )

    def select(part):
        return [r for r in rows if r["part"] == part]

    if not (out / "heads.json").exists():
        trial = screen(scope, select("dev"))
        save(out / "heads.json", dict(trial, prior=prior))
    heads = read(out / "heads.json")
    print(group, policy, heads["order"][:3], flush=True)
    weights = {
        fmt: dictionaries(scope, select("train"), select("dev"), fmt, out)
        for fmt in FORMATS
    }
    for part in problems.FAMILIES:
        for fmt in FORMATS:
            target = out / f"{part}-{fmt}.json"
            if not target.exists():
                test(scope, select(part), fmt, heads, weights, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--parents", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--scale", type=int, default=1)
    p.add_argument("--size", choices=["3b", "275m"], default="275m")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--policies", nargs="+", default=["base"])
    a = p.parse_args()
    torch.set_num_threads(3)
    for seed in a.seeds:
        group = runner.identifier(a.size, seed)
        root = a.parents / group if a.parents else None
        model = load(root, a.size, a.device)
        scope = Instrument(model, a.batch)
        initial = model.snapshot()
        for name in a.policies:
            if name == "base":
                model.restore(initial)
                digest = "base"
            else:
                if name in ARMS and a.size == "275m":
                    parent = a.work / "weights" / f"{seed}-101" / name
                    path = parent / "48"
                    digest = read(parent / "complete.json")["digests"]["48"]
                elif name in ("sft", "dpo_ai") and root:
                    path = root / name
                    digest = read(root / "verified.json")[name]
                else:
                    p.error("Unknown policy or missing parents")
                if digest != sha(path / "adapter_model.safetensors"):
                    raise ValueError("Wrong adapter")
                reload(model, path, None)
            model.peft.eval()
            with torch.no_grad():
                run(scope, group, name, a.work, digest, a.scale)


if __name__ == "__main__":
    main()
