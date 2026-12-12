"""Shared Hugging Face loader for AI2's Olmicro base checkpoints."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# The Hub repos contain Python code. Keep it pinned to the release even when
# an experiment selects earlier weights with --revision.
REVISIONS = {
    "275m": "04437a6ce781aa9fbd3063f74d372cf7e1999c06",
    "450m": "24b0186980af347b9bad0ffc5b43363fef50892b",
    "810m": "20b0f7e2f60945e1c301a59587f093e934395854",
    "1.4b": "fa0993b51e6b1d0152332f4988edb7ddf9c66aeb",
    "2.7b": "7a7826f1f95306b8e8f11da69a4ae6905dceab89",
}


def add_model_args(parser: argparse.ArgumentParser, *, default_size="275m"):
    parser.add_argument(
        "--size", "--model", "-m", type=str.lower, choices=[*REVISIONS, "3b"], default=default_size,
        help="Default %(default)s. 3b is an alias for 2.7b.",
    )
    parser.add_argument("--revision", help="HF weights branch or commit, e.g. stage1-step0100000")
    parser.add_argument(
        "--device", choices=["auto", "cuda", "mps", "cpu"], default="auto",
        help="Auto prefers CUDA, then Apple MPS, then CPU.",
    )


def checkpoint(size, revision=None):
    size = size.lower()
    if size == "3b":
        size = "2.7b"
    if size not in REVISIONS:
        raise ValueError(f"Unknown Olmicro size {size!r}. Choose from {', '.join(REVISIONS)}.")
    repo = f"allenai/olmicro-{size}-base"
    return repo, {
        "revision": revision or REVISIONS[size],
        "code_revision": REVISIONS[size],
        "trust_remote_code": True,
    }


def load_model(size="275m", *, revision=None, device="auto", dtype=None):
    """Return (tokenizer, model) ready for completion or adaptation."""
    repo, options = checkpoint(size, revision)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable. Check the GPU runtime.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable. Try --device cpu.")
    if dtype is None:
        bf16 = device == "mps" or (device == "cuda" and torch.cuda.is_bf16_supported())
        dtype = torch.bfloat16 if bf16 else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(repo, **options)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, **options)
    return tokenizer, model.to(device).eval()
