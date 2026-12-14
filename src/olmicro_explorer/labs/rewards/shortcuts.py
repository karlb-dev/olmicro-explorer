"""Fit paired style and length baselines using only the original reward training set."""

import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from ...files import digest, read_json
from ...models.loader import checkpoint
from ..suggestion.preference import CUES, features
from .analysis import LABELS, unpack
from .score import write


def pair_features(tok, r):
    def counts(ids):
        cues = features(tok.decode(ids, skip_special_tokens=True))
        return np.array([len(ids) - 1, *[cues[k] for k in CUES]], dtype=float)

    return counts(r["win"]) - counts(r["lose"])


def logistic(x, y, penalty=0.01):
    """Zero intercept makes the preferred answer invariant to how a pair is ordered."""
    scale = np.maximum(np.sqrt((x * x).mean(0)), 1e-8)
    z = x / scale
    w = np.zeros(z.shape[1])
    for _ in range(40):
        p = np.exp(-np.logaddexp(0, -z @ w))
        score = z.T @ (p - y) / len(y) + penalty * w
        if np.linalg.norm(score) < 1e-10:
            break
        h = z.T @ ((p * (1 - p))[:, None] * z) / len(y) + penalty * np.eye(len(w))
        w -= np.linalg.solve(h, score)
    else:
        raise ValueError("Logistic fit did not converge")
    return w / scale


def main(root):
    manifest = read_json(root / "manifest.json")
    path = root.parent / "split.json.gz"
    folder = root / "reward_lab"
    source = folder / "holdout.json.gz"
    if digest(path) != manifest["audit"]["prepared_sha256"]:
        raise ValueError("Unexpected training data")
    train = unpack(path)["splits"]["rm"]
    test = unpack(source)["rows"]
    if [r["pid"] for r in train] != manifest["splits"]["rm"] or {
        r["pid"] for r in train
    } & {r["pid"] for r in test}:
        raise ValueError("Leaked prompt")
    repo, opts = checkpoint("3b")
    if (repo, opts["revision"]) != (manifest["model"], manifest["revision"]):
        raise ValueError("Different tokenizer")
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, **opts)
    x, z = [
        np.stack([pair_features(tok, r) for r in records]) for records in (train, test)
    ]
    output = {
        "code": digest(Path(__file__)),
        "features": digest(Path(__file__).parents[1] / "suggestion/preference.py"),
        "source": digest(source),
        "train": digest(path),
        "fields": ["length", *CUES],
        "fits": {},
    }
    for label in LABELS:
        y = np.array([float(label == "human" or r["agrees"]) for r in train])
        output["fits"][label] = {}
        for name, cols in (
            ("length", slice(0, 1)),
            ("style", slice(1, None)),
            ("both", slice(None)),
        ):
            w = logistic(x[:, cols], y)
            output["fits"][label][name] = {
                "weights": w.tolist(),
                "margin": (z[:, cols] @ w).tolist(),
            }
            print(label, name, w)
    write(folder / "shortcuts.json.gz", output)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
