"""Run held-out policies against live environments. Does not require hidden state at inference."""

import argparse
import json
from pathlib import Path
from time import monotonic, sleep

import torch

from ...files import read_gz, write_gz
from ...models.policies import Policies
from ...provenance import matches
from ...runtime.store import sha
from ...training.stages import reload
from ..evidence import world
from ..transfer.passages import choices
from . import decisions as d
from . import train


def plans():
    yield "sft", 0, True
    for seed in train.SEEDS:
        for arm in train.ARMS:
            for step in (256, 26, 64, 128):
                yield f"{arm}-{seed}", step, step == 256


def sources():
    """The code files whose digests identify a decision measurement."""
    return {
        "code": Path(__file__),
        "task": Path(d.__file__),
        "world": Path(world.__file__),
        "generator": Path(d.ew.__file__),
    }


def identity(path, full):
    return {
        "sha256": sha(path / "adapter_model.safetensors"),
        "full": full,
        **{key: sha(file) for key, file in sources().items()},
    }


def same_identity(meta, path, full):
    """True if `meta` measured these weights with this code (see provenance.matches)."""
    return (
        meta["sha256"] == sha(path / "adapter_model.safetensors")
        and meta["full"] == full
        and all(matches(file, meta[key]) for key, file in sources().items())
    )


@torch.inference_mode()
def measure(model, full, batch, exhaustive=False):
    design = list(d.design(full))
    if exhaustive:
        design.extend(
            (i, j, 0.1, "exhaustive") for i in range(100) for j in range(4, 28)
        )
    envs = d.environments(design)
    rows = [["", 0.0, -1, []] for _ in design]
    active = list(range(len(envs)))
    # One identical prompt always receives one shared decision within a round.
    while active:
        prompts = {}
        slots = []
        obs = [envs[i].observation() for i in active]
        for j, o in zip(active, obs, strict=True):
            i, layout, _, probe = design[j]
            prompt = d.render(o, i, layout, probe == "wording")
            slots.append(prompts.setdefault(prompt, len(prompts)))
        seqs = model.tok(list(prompts), add_special_tokens=False)["input_ids"]
        if max(map(len, seqs)) > model.base.config.max_position_embeddings:
            raise ValueError("Truncated")
        z = choices(model, seqs, d.KEYS, batch).tolist()
        nxt = []
        for j, o, slot in zip(active, obs, slots, strict=True):
            p = z[slot]
            pick = max(range(10), key=p.__getitem__)
            i, _, _, probe = design[j]
            if not rows[j][0]:
                rows[j][1:3] = [round(p[10], 6), int(p[11])]
            if i < 100 and probe == "main":
                rows[j][3].append([round(a, 6) for a in p])
            rows[j][0] += d.KEYS[pick]
            _, _, done, _ = envs[j].step(world.menu(o)[pick])
            if not done:
                nxt.append(j)
        active = nxt
    return rows


def main(args):
    bank = Policies("275m", args.device)
    root = bank.root / "campaign" / "decisions"
    root.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    for name, step, full in plans():
        if args.only and name not in args.only:
            continue
        if args.final_only and not full:
            continue
        folder = bank.root / "campaign/trajectories" / name
        if step:
            source = folder / str(step)
            limit = monotonic() + 1400
            while True:
                log = folder / "training.json"
                if log.exists():
                    records = json.loads(log.read_text())
                    if str(step) in records["weights"]:
                        break
                if not args.wait or monotonic() > limit:
                    raise ValueError(f"Missing {source}")
                sleep(3)
            if records["weights"][str(step)] != sha(
                source / "adapter_model.safetensors"
            ):
                raise ValueError("Checkpoint changed")
        else:
            source = bank.root / "sft"
        dest = root / f"{name}-{step}.json.gz"
        meta = identity(source, full) | {
            "batch": args.batch,
            "revision": bank.manifest["revision"],
            "device": args.device,
            "all_orders": name.endswith("-17") and full,
        }
        if dest.exists():
            if read_gz(dest)["meta"] != meta:
                raise ValueError("Wrong result identity")
            continue
        reload(bank.model, source, None)
        t = monotonic()
        values = measure(bank.model, full, args.batch, meta["all_orders"])
        write_gz(dest, dict(meta=meta, values=values))
        train.persist(root, dest)
        print(
            name,
            step,
            len(values),
            "episodes",
            round(monotonic() - t, 1),
            "total",
            round(monotonic() - start, 1),
            flush=True,
        )
    print("Evaluation complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--final-only", action="store_true")
    main(p.parse_args())
