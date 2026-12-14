"""Validate offline weights, adapter completeness and CUDA availability without training."""

import importlib.metadata
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from ..models.policies import DEFAULTS, POLICIES, verify
from .bases import HERE, sha


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A Colab GPU is required")
    print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
    for name, version in {
        "peft": "0.22.0",
        "tokenizers": "0.22.2",
        "transformers": "5.15.1",
        "fla-core": "0.6.1",
        "flash-linear-attention": "0.6.1",
    }.items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"Unexpected {name}")
    for size, config in json.loads((HERE / "bases.json").read_text()).items():
        root = DEFAULTS[size]
        verify(root, size, POLICIES)
        path = (
            Path(os.environ["HF_HOME"])
            / "hub"
            / ("models--" + config["repo"].replace("/", "--"))
            / "snapshots"
            / config["revision"]
        )
        base = json.loads((path / "config.json").read_text())
        names = (*POLICIES, "reward_ai", "reward_human")
        for name in names:
            f = root / name
            cfg = json.loads((f / "adapter_config.json").read_text())
            if (
                cfg["revision"] != config["revision"]
                or cfg["base_model_name_or_path"] != config["repo"]
            ):
                raise ValueError(name)
            with safe_open(f / "adapter_model.safetensors", framework="pt") as w:
                if len(w.keys()) != 4 * base["num_hidden_layers"]:
                    raise ValueError(name)
            if name.startswith(("ppo_", "reward_")):
                with safe_open(f / "head.safetensors", framework="pt") as w:
                    if list(w.get_slice("weight").get_shape()) != [
                        1,
                        base["hidden_size"],
                    ]:
                        raise ValueError(name)
            if (
                name.startswith("reward_")
                and not json.loads((f / "scale.json").read_text())["scale"] > 0
            ):
                raise ValueError(name)
        print(size, "7 policies + 2 reward models + 2 PPO critics verified", flush=True)
    run = DEFAULTS["3b"]
    if (
        sha(run.parent / "split.json.gz")
        != json.loads((run / "manifest.json").read_text())["audit"]["prepared_sha256"]
    ):
        raise ValueError("Wrong prepared inputs")


if __name__ == "__main__":
    main()
