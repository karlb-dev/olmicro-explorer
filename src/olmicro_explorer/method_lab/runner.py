"""Shared selection, identity checks and padding-aware measurements."""

from pathlib import Path

from ..studies.common import load, read, sha
from . import panel

POLICIES = (
    "sft",
    "dpo_ai",
    "dpo_human",
    "grpo_human",
    "grpo_ai",
    "ppo_ai",
    "ppo_human",
)


def args(parser):
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", choices=("275m", "3b"), default="275m")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument(
        "--parents", type=Path, help="Root of extracted matched replication runs"
    )
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument(
        "--policies", nargs="+", default=["base"], choices=("base", *POLICIES)
    )
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--scale", type=int, default=1)


def identifier(size, seed):
    return ("big" if size == "3b" else "small") + f"-{seed}"


def parent(a):
    return a.parents / identifier(a.size, a.seed) if a.parents else None


def path_for(a, arm):
    if arm == "base":
        return None
    root = parent(a)
    if root is None:
        raise ValueError("Supply --parents for trained policies")
    if (root / arm).is_dir():
        path = root / arm
        if sha(path / "adapter_model.safetensors") != read(root / "verified.json")[arm]:
            raise ValueError(f"Wrong parent adapter {arm}")
        return path
    if not a.trajectory:
        raise ValueError(f"Missing {arm}. Supply --trajectory for new fits.")
    path = a.trajectory / root.name / arm
    info = read(path / "complete.json")
    step = str(info["steps"])
    if info["digests"][step] != sha(path / step / "adapter_model.safetensors"):
        raise ValueError("Trajectory digest mismatch")
    return path / step


def directory(a):
    return a.out / identifier(a.size, a.seed)


def models(a):
    from ..experiment import reload
    from ..mechanics.instrument import Instrument

    m = load(parent(a), a.size, a.device)
    scope = Instrument(m, a.batch)
    base = m.snapshot()
    for arm in a.policies:
        path = path_for(a, arm)
        if path is None:
            m.restore(base)
        else:
            reload(m, path, None)
        m.peft.eval()
        print("Loaded", a.size, a.seed, arm, flush=True)
        yield (
            scope,
            arm,
            sha(path / "adapter_model.safetensors") if path is not None else "base",
        )


def select_rows(a, parts=panel.PARTS):
    return [r for r in panel.load_rows(a.panel, a.scale) if r["part"] in parts]


def blocks(scope):
    types = scope.model.base.config.layer_types
    return [i + 1 for i, k in enumerate(types) if k == "full_attention"]


def batches(scope, texts):
    import torch

    seqs = [scope.encode(s) for s in texts]
    indices = sorted(range(len(texts)), key=lambda i: len(seqs[i]))
    for i in range(0, len(indices), scope.batch):
        ix = indices[i : i + scope.batch]
        width = max(len(seqs[j]) for j in ix)
        ids = torch.tensor(
            [
                seqs[j] + [scope.model.tok.pad_token_id] * (width - len(seqs[j]))
                for j in ix
            ],
            device=scope.device,
        )
        pos = torch.tensor([len(seqs[j]) - 1 for j in ix], device=scope.device)
        yield ix, ids, pos
