"""Exploratory cross-size evaluation on the exact same fresh prompts, locally."""

import gzip
import json
import sys
from pathlib import Path
from time import monotonic

from transformers import AutoTokenizer

from basic_inference.olmicro import checkpoint

from .score import (
    STAGES,
    Example,
    Model,
    fingerprints,
    load_model,
    read,
    reload,
    sha,
    values,
    write,
)


def main(root, large):
    start = monotonic()
    small = read(root / "manifest.json")
    other = read(large / "manifest.json")
    folder = root / "reward_lab"
    folder.mkdir(exist_ok=True)
    source = large / "reward_lab" / "holdout.json.gz"
    study = json.loads(gzip.decompress(source.read_bytes()))
    if small["splits"] != other["splits"] or small["probe_ids"] != other["probe_ids"]:
        raise ValueError("Different training sets")
    repo, opts = checkpoint("3b")
    if (repo, opts["revision"]) != (other["model"], study["revision"]):
        raise ValueError("Different parent")
    ref = AutoTokenizer.from_pretrained(repo, local_files_only=True, **opts)
    if small["model"] != "allenai/olmicro-275m-base":
        raise ValueError("Expected 275M")
    tok, base = load_model("275m", revision=small["revision"], device="mps")
    if (
        ref.backend_tokenizer.to_str() != tok.backend_tokenizer.to_str()
        or tok.eos_token_id != ref.eos_token_id
    ):
        raise ValueError("Different tokenizer")
    rows = [Example(**r) for r in study["rows"]]
    model = Model(base, tok)
    result = {
        "code": sha(Path(__file__)),
        "scorer": sha(Path(__file__).with_name("score.py")),
        "input": sha(source),
        "ids": [r.pid for r in rows],
        "models": {},
    }
    for k in STAGES:
        head = model.head() if k.startswith("reward_") else None
        reload(model, root / k, head)
        result["models"][k] = {
            "hashes": fingerprints(root, k),
            "scores": values(model, rows, head, 8),
        }
        write(folder / "small.json.gz", result)
        print(round(monotonic() - start, 1), k, len(rows), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
