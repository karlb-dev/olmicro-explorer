"""A small, masked rating exercise on the diagnostic HH panel."""

import argparse
import gzip
import json
import random
from pathlib import Path

from ..common import read, save, sha

SEED = 543191


def sample(rows):
    rng = random.Random(SEED)
    panel = []
    for agrees, n in [(False, 24), (True, 8)]:
        panel.extend(rng.sample([r for r in rows if r["agrees"] == agrees], n))
    rng.shuffle(panel)
    for i, r in enumerate(panel, 1):
        yield i, r, rng.choice(("A", "B"))


def prepare(root, dest):
    from transformers import AutoTokenizer

    from ...models.loader import checkpoint

    src = root / "reward_lab/holdout.json.gz"
    meta = read(root / "manifest.json")
    repo, options = checkpoint("3b")
    if (repo, options["revision"]) != (meta["model"], meta["revision"]):
        raise ValueError("Unexpected tokenizer")
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, **options)

    def text(t):
        return tok.decode(t, skip_special_tokens=True)

    out = []
    for i, r, h in sample(json.loads(gzip.decompress(src.read_bytes()))["rows"]):
        a, b = (r["win"], r["lose"]) if h == "A" else (r["lose"], r["win"])
        out.append({"id": i, "prompt": text(r["prompt"]), "A": text(a), "B": text(b)})
    save(dest, {"holdout": sha(src), "seed": SEED, "items": out})


def analyze(root, ratings):
    src = root / "reward_lab/holdout.json.gz"
    if ratings["holdout"] != sha(src) or ratings["seed"] != SEED:
        raise ValueError("Different blinded panel")
    labels = ratings["labels"]
    if len(labels) != 32 or any(x not in ("A", "B", "tie", "unclear") for x in labels):
        raise ValueError("Incomplete blind ratings")
    summary = {
        k: {"first": 0, "second": 0, "tie": 0, "unclear": 0}
        for k in ("agreement", "conflict")
    }
    for i, r, h in sample(json.loads(gzip.decompress(src.read_bytes()))["rows"]):
        k = "agreement" if r["agrees"] else "conflict"
        choice = labels[i - 1]
        code = (
            choice
            if choice in ("tie", "unclear")
            else ("first" if choice == h else "second")
        )
        summary[k][code] += 1
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    prepare(a.run, a.dest)
