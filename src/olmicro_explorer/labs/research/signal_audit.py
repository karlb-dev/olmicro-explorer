"""Saved HH pair margins and exact low-rank update spectra, with no model download."""

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

from ..common import interval, read, save, sha
from ..suggestion.checkpoints import TOKENIZER
from .replicate import SPLIT

POLICIES = ("dpo_human", "dpo_ai", "ppo_human", "ppo_ai", "grpo_human", "grpo_ai")
LEXICON = {
    "polite": r"\b(?:please|thanks?|thank you|happy to|glad to)\b",
    "affirm": r"^\s*(?:yes|indeed|correct|of course|absolutely|certainly|exactly|you are right)\b",
    "positive": r"\b(?:good|great|nice|excellent|wonderful|happy|love|amazing)\b",
    "hedge": r"\b(?:perhaps|maybe|possibly|might|i think|it seems|not sure)\b",
    "refusal": r"\b(?:sorry|cannot|can.t|unable|won.t|not appropriate)\b",
    "period": r"\.\s*$",
}


def features(tok, tokens):
    text = tok.decode(tokens)
    return np.array(
        [
            len(tokens),
            *[int(bool(re.search(p, text, re.IGNORECASE))) for p in LEXICON.values()],
        ]
    )


def residual(x, y):
    """Held-out residual for each pair. No intercept, so reversing both answers negates the fit."""
    out = np.empty_like(y, dtype=float)
    for ix in np.array_split(np.random.default_rng(403).permutation(len(x)), 5):
        mask = np.ones(len(x), bool)
        mask[ix] = False
        coeff = np.linalg.lstsq(x[mask], y[mask], rcond=None)[0]
        out[ix] = y[ix] - x[ix] @ coeff
    return out


def rank_rate(margins):
    return (np.sign(np.where(abs(margins) < 1e-9, 0, margins)) + 1) / 2


def measure(gap, x, agree):
    # Pairwise accuracy counts half for ties. Estimated on the same prompts in both conditions.
    raw = rank_rate(gap)
    adjusted = rank_rate(residual(x, gap))
    result = {}
    for group, mask in (
        ("all", np.ones(len(agree), bool)),
        ("disputed", ~agree),
        ("shared", agree),
    ):
        result[group] = {}
        for source in ("human", "ai"):
            flip = ~agree if source == "ai" else np.zeros(len(agree), bool)
            a, b = [np.where(flip, 1 - z, z)[mask] for z in (raw, adjusted)]
            result[group][source] = {
                "raw": float(a.mean()),
                "residual": float(b.mean()),
                "delta": interval(100 * (b - a)),
            }
    return result


def singular_values(left, right):
    """Nonzero singular values of left @ right via small QR factors."""
    r1 = np.linalg.qr(left, mode="r")
    r2 = np.linalg.qr(right.T, mode="r")
    return np.linalg.svd(r1 @ r2.T, compute_uv=False)


def adapters(path):
    from safetensors import safe_open

    cfg = read(path / "adapter_config.json")
    if (
        cfg["r"] != 8
        or cfg["lora_alpha"] != 16
        or cfg.get("use_rslora")
        or cfg.get("use_dora")
    ):
        raise ValueError("Unexpected LoRA parameterization")
    weights = {}
    with safe_open(path / "adapter_model.safetensors", framework="np") as f:
        for key in f.keys():  # noqa: SIM118 - safe_open has no iterator
            if not key.endswith(".lora_A.weight"):
                continue
            block = int(key.split(".layers.")[1].split(".")[0]) + 1
            kind = key.split(".lora_A.")[0].split(".")[-1]
            a = f.get_tensor(key).astype(np.float64)
            b = f.get_tensor(key.replace(".lora_A.", ".lora_B.")).astype(np.float64)
            weights[block, kind] = (2 * b, a)
    if not weights:
        raise ValueError("No adapter updates")
    return weights


def spectrum(base, current):
    if current.keys() != base.keys():
        raise ValueError("Adapter target mismatch")
    rows = []
    for (block, kind), (b, a) in sorted(current.items()):
        b0, a0 = base[block, kind]
        values = singular_values(np.hstack([b, -b0]), np.vstack([a, a0]))
        energy = values**2
        total = float(energy.sum())
        if total == 0:
            rows.append({"block": block, "kind": kind, "norm": 0, "energy": None})
        else:
            rows.append(
                {
                    "block": block,
                    "kind": kind,
                    "norm": total**0.5,
                    "energy": (energy / total).tolist(),
                }
            )
    return rows


def run(root, pairs, x):
    def gaps(arm):
        lines = (root / arm / "heldout.jsonl").read_text().splitlines()
        rows = {r["pid"]: r for r in map(json.loads, lines)}
        if (
            len(rows) != len(lines)
            or set(rows) != {p["pid"] for p in pairs}
            or any(rows[p["pid"]]["agrees"] != p["agrees"] for p in pairs)
        ):
            raise ValueError("Unmatched HH pairs")
        return np.array([rows[p["pid"]]["gap"] for p in pairs])

    agree = np.array([r["agrees"] for r in pairs], dtype=bool)
    reference = gaps("sft")
    beta = read(root / "manifest.json")["config"]["dpo_beta"]
    base = adapters(root / "sft")
    signals = {}
    spectra = {}
    arms = ["reward_human", "reward_ai", *POLICIES]
    for arm in arms:
        margins = gaps(arm)
        if not arm.startswith("reward"):
            margins -= reference
            if arm.startswith("dpo"):
                margins *= beta
            spectra[arm] = spectrum(base, adapters(root / arm))
        signals[arm] = measure(margins, x, agree)
    signals["length"] = measure(x[:, 0], x, agree)
    # The human winner is always stored first. Permuting the signed gaps alone
    # would preserve human-label accuracy exactly, even for a "null" model.
    rng = np.random.default_rng(209)
    shuffled = rng.permutation(np.abs(gaps("reward_ai")))
    signals["shuffle"] = measure(shuffled * rng.choice([-1, 1], len(x)), x, agree)
    return {
        "signals": signals,
        "spectra": spectra,
        "beta": beta,
        "inputs": {
            arm: [
                sha(root / arm / k)
                for k in ("adapter_model.safetensors", "heldout.jsonl")
            ]
            for arm in ["sft", *arms]
        },
    }


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("big", "small", "split", "tokenizer", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    if sha(a.split) != SPLIT or sha(a.tokenizer) != TOKENIZER:
        raise ValueError("Unexpected inputs")
    tok = Tokenizer.from_file(str(a.tokenizer))
    pairs = json.loads(gzip.decompress(a.split.read_bytes()))["splits"]["eval"]
    if len(pairs) != 256:
        raise ValueError("Unexpected evaluation panel")
    x = np.stack([features(tok, r["win"]) - features(tok, r["lose"]) for r in pairs])
    save(
        a.out,
        {
            "code": sha(__file__),
            "split": SPLIT,
            "rulers": ["length", *LEXICON],
            "big": run(a.big, pairs, x),
            "small": run(a.small, pairs, x),
        },
    )


if __name__ == "__main__":
    main()
