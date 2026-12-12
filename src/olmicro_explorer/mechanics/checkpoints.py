"""Pin exactly the weights used in the earlier three-stage replay."""

import hashlib
from pathlib import Path

STAGES = {
    "pretrain": (
        "bd6cbc0f26643effe727dd652844ffc8d1d79b0a",
        "192e3ac7cf17e47e8a42a7e637d3a50b12a084b916b7bff95dc5c23df3b55afe",
    ),
    "midtrain": (
        "1f1aaa52c5ec00ec8b8ec4a3490bda267d4ca30a",
        "e2efd84c71ad39bb92ed7aaa1854ef0dea2e6a6ab41e0b3702e336191018a9c1",
    ),
    "base": (
        "7a7826f1f95306b8e8f11da69a4ae6905dceab89",
        "fea6c5fff8fa33771978cdc47eab87f0e2b8f28c284734dde29f5dbdb65ad64a",
    ),
}
TOKENIZER = "18e309ad7f9c60037eaf26aca401a96128187cad2bdfa01a508dca7526bf6300"


def fetch():
    from huggingface_hub import snapshot_download

    for stage, (revision, weights) in STAGES.items():
        print("Checking", stage, revision, flush=True)
        files = [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ]
        if stage == "base":
            files += ["configuration_olmicro.py", "modeling_olmicro.py"]
        root = Path(
            snapshot_download(
                "allenai/olmicro-2.7b-base", revision=revision, allow_patterns=files
            )
        )
        for name, expect in [
            ("model.safetensors", weights),
            ("tokenizer.json", TOKENIZER),
        ]:
            with (root / name).open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != expect:
                    raise ValueError(f"Checksum failed for {stage}/{name}")
        print("Verified", stage, flush=True)


if __name__ == "__main__":
    fetch()
