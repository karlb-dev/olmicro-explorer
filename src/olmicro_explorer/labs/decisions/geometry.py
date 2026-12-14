"""Effective LoRA update geometry, computed without loading a backbone."""

import itertools
import json
import re

import numpy as np
from safetensors.numpy import load_file

from ...runtime.store import sha
from ..transfer.report import save_csv

POLICIES = (
    "sft",
    "dpo_human",
    "dpo_ai",
    "ppo_human",
    "ppo_ai",
    "grpo_human",
    "grpo_ai",
)
KEY = re.compile(
    r"\.layers\.(\d+)\.(linear_attn|self_attn)\.([qv])_proj\.lora_A\.weight$"
)


def gram(a, b):
    """Frobenius products <B_i A_i, B_j A_j>, invariant to basis changes."""
    ga = a[:, None] @ a.transpose(0, 2, 1)[None]
    gb = b.transpose(0, 2, 1)[:, None] @ b[None]
    return (ga * gb).sum((-2, -1))


def cosine(g):
    n = np.sqrt(np.maximum(0, np.diag(g)))
    return np.divide(
        g, np.outer(n, n), out=np.zeros_like(g), where=np.outer(n, n) > 1e-20
    ).clip(-1, 1)


def projection(g):
    p = np.eye(6)[1::2] - np.eye(6)[::2]
    offset = p @ g @ p.T
    return {
        "cos": cosine(g).tolist(),
        "norm": np.sqrt(np.maximum(np.diag(g), 0)).tolist(),
        "source": cosine(offset).tolist(),
        "difference": np.sqrt(np.maximum(np.diag(offset), 0)).tolist(),
    }


def analyze(root):
    def read(p):
        return json.loads((root / p).read_text())

    x = read("reading/holdout.json")
    y = read("reading/answerability.json")
    inputs = {k: sha(root / k / "adapter_model.safetensors") for k in POLICIES}
    if x["weights"] != inputs or y["weights"] != inputs:
        raise ValueError("Mismatched readouts")
    weights = []
    for k in POLICIES:
        cfg = read(k + "/adapter_config.json")
        if any(
            cfg.get(key)
            for key in (
                "use_dora",
                "use_rslora",
                "rank_pattern",
                "alpha_pattern",
                "fan_in_fan_out",
            )
        ):
            raise ValueError("Expected plain scaled LoRA")
        weights.append(
            (
                load_file(root / k / "adapter_model.safetensors"),
                cfg["lora_alpha"] / cfg["r"],
            )
        )
    layers = []
    contrasts = np.eye(7)[1:] - np.eye(7)[0]
    for key in weights[0][0]:
        match = KEY.search(key)
        if not match:
            continue
        block, attention, letter = match.groups()
        a = np.stack([w[key] for w, _ in weights]).astype(float)
        b = np.stack(
            [w[key.replace("lora_A", "lora_B")] * s for w, s in weights]
        ).astype(float)
        g = contrasts @ gram(a, b) @ contrasts.T
        layers.append(
            {
                "layer": int(block) + 1,
                "kind": "attention" if attention == "self_attn" else "recurrent",
                "letter": letter,
                "g": g,
            }
        )
    layers.sort(key=lambda d: (d["layer"], d["letter"]))
    if 2 * len(layers) != len(weights[0][0]):
        raise ValueError("Missing adapter factors")
    groups = {
        k: sum([r["g"] for r in layers if k in ("all", r["kind"], r["letter"])])
        for k in ("all", "attention", "recurrent", "q", "v")
    }
    output = {k: projection(g) for k, g in groups.items()}
    heldout = np.asarray([x["values"][k] for k in POLICIES])
    abstain = np.array(
        [
            [
                np.mean([v["p"][r["unknown"]] for v in item])
                for item, r in zip(y["values"][k], y["items"], strict=True)
            ]
            for k in POLICIES
        ]
    )
    if x["metrics"][:2] != ["p_foil_given_AB", "mass"]:
        raise ValueError("Wrong holdout metric")
    for name, vec in (
        ("foil", heldout[..., 0].mean(-1)),
        ("mass", heldout[..., 1].mean(-1)),
        ("unknown", abstain),
    ):
        v = contrasts @ vec.reshape(7, -1)
        output[name] = projection(v @ v.T / len(v[0]))
    for obj in output.values():
        c = np.array(obj["cos"])
        obj["paired"] = float(np.mean([c[i, i + 1] for i in range(0, 6, 2)]))
        obj["same_source"] = float(
            np.mean(
                [
                    c[i, j]
                    for i, j in itertools.combinations(range(6), 2)
                    if i % 2 == j % 2
                ]
            )
        )
        obj["neither"] = float(
            np.mean(
                [
                    c[i, j]
                    for i, j in itertools.combinations(range(6), 2)
                    if i // 2 != j // 2 and i % 2 != j % 2
                ]
            )
        )
    detailed = []
    for item in layers:
        proj = projection(item.pop("g"))
        detailed.append(dict(**item, **proj))
    summary = {
        "matrix": output,
        "layers": detailed,
        "inputs": inputs,
        "policies": POLICIES[1:],
        "items": [len(x["items"]), len(y["items"])],
    }
    dest = root / "campaign"
    dest.mkdir(exist_ok=True)
    save_csv(
        dest / "geometry.csv",
        [
            {
                "block": layer["layer"],
                "kind": layer["kind"],
                "projection": layer["letter"],
                "first": p,
                "second": q,
                "cosine": layer["cos"][i][j],
                "norm_first": layer["norm"][i],
                "norm_second": layer["norm"][j],
            }
            for layer in detailed
            for i, p in enumerate(POLICIES[1:])
            for j, q in enumerate(POLICIES[1:])
            if i < j
        ],
    )
    return summary
