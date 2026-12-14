"""Shared primitives for the private, resumable study workspace."""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    )
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def check_plan(folder, meta):
    path = folder / "plan.json"
    if path.exists():
        if read(path) != meta:
            raise ValueError(
                f"Inputs or plan changed at {folder}. Choose a fresh destination."
            )
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Untracked data in {folder}")
    else:
        save(path, meta)


def interval(vals):
    """The caller supplies one mean or paired difference per independent item."""
    vals = np.asarray(vals, dtype=float)
    if not len(vals):
        return None
    rg = np.random.default_rng(1337)
    boot = np.concatenate(
        [rg.choice(vals, (250, len(vals))).mean(1) for _ in range(40)]
    )
    return [len(vals), float(vals.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]


def load(root, size="3b", device="auto", revision=None):
    import torch

    from ..models.loader import load_model
    from ..models.lora import Model

    # Turing has FP16 tensor cores but lacks native BF16.
    dtype = None
    if (
        device in ("auto", "cuda")
        and torch.cuda.is_available()
        and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        dtype = torch.float16
    tok, base = load_model(size, device=device, revision=revision, dtype=dtype)
    if root is not None:
        m = read(root / "manifest.json")
        if m["revision"] != base.config._commit_hash or m["model"] != base.name_or_path:
            raise ValueError("Adapters do not match this checkpoint")
    model = Model(base, tok)
    if dtype == torch.float16 and torch.cuda.get_device_capability() == (7, 5):
        # The 64-token FLA backward kernel requires 72 KiB per block on Turing.
        from functools import partial

        for layer in base.modules():
            fn = getattr(layer, "chunk_gated_delta_rule", None)
            if fn is not None and fn.__module__.startswith("fla."):
                layer.chunk_gated_delta_rule = partial(fn, chunk_size=32)
                model.fla_chunk = 32
    return model


def manifest(model, code, **kw):
    import torch

    return dict(
        version=1,
        revision=model.base.config._commit_hash,
        device=str(model.device),
        dtype=str(model.base.dtype),
        torch=str(torch.__version__),
        code=sha(code),
        gpu=torch.cuda.get_device_name() if model.device.type == "cuda" else None,
        **({"fla_chunk": model.fla_chunk} if hasattr(model, "fla_chunk") else {}),
        **kw,
    )
