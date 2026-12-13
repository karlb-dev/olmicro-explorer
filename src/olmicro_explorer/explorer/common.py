"""Shared vocabulary for the explorer: weight sets, lineage, loading and statistics.

Everything here is offline and model-free. The explorer reads only files that a run
directory already holds, so a rebuild never loads weights or calls a judge.
"""

import gzip
import json
import math
import re
from pathlib import Path

import numpy as np

# Known trained policies, in the order every view uses. SFT is the shared control.
POLICIES = ["sft", "dpo_human", "dpo_ai", "ppo_human", "ppo_ai", "grpo_human", "grpo_ai"]
REWARDS = ["reward_human", "reward_ai"]

# Released checkpoints that measurements can attach to, in lineage order.
STAGES = ["pretrain", "midtrain", "base"]
WEIGHTS = [*STAGES, *POLICIES]

# Training stages in the order a run trains them.
TRAINING = ["sft", "dpo_human", "dpo_ai", "reward_human", "reward_ai", "ppo_human", "ppo_ai", "grpo_human", "grpo_ai"]

LABELS = {
    "pretrain": "Pretraining",
    "midtrain": "Midtraining",
    "base": "Final base",
    "sft": "SFT",
    "reward_human": "Human RM",
    "reward_ai": "AI RM",
    "dpo_human": "DPO human",
    "dpo_ai": "DPO AI",
    "ppo_human": "PPO human",
    "ppo_ai": "PPO AI",
    "grpo_human": "GRPO human",
    "grpo_ai": "GRPO AI",
}


def label(name):
    """Display name for a weight set; unknown ids keep a readable form of their key."""
    return LABELS.get(name) or name.replace("_", " ")


def method(name):
    """dpo / ppo / grpo / sft / reward / stage."""
    if name in STAGES:
        return "stage"
    return name.split("_")[0]


def source(name):
    """human / ai / None."""
    if name.endswith("_human"):
        return "human"
    if name.endswith("_ai"):
        return "ai"
    return None


def ordered(names, order=WEIGHTS + REWARDS):
    """Known ids in canonical order, then unknown ids alphabetically."""
    names = set(names)
    return [n for n in order if n in names] + sorted(names - set(order))


def judge_label(model):
    """'claude-sonnet-5-5' -> 'Sonnet 5.5'; anything else keeps its id."""
    m = re.fullmatch(r"claude-([a-z]+)-(\d+)-(\d+)(?:-\d{8})?", model or "")
    if m:
        return f"{m[1].capitalize()} {m[2]}.{m[3]}"
    return model


def lineage(present=None):
    """Nodes of the training lineage. `kind` separates weights from reward models.

    PPO and GRPO actors start from SFT and take their reward from a frozen reward model,
    so they carry two parents: `parent` (weights) and `reward` (the scorer). With
    `present`, only those weight sets (and the reward models they need) are returned.
    """
    names = [*STAGES, "sft", *REWARDS, *POLICIES[1:]]
    if present is not None:
        present = set(present)
        need = {"reward_" + source(p) for p in present if method(p) in ("ppo", "grpo") and source(p)}
        names = [n for n in names if n in present or n in need]
    nodes = []
    for name in names:
        parent = {"pretrain": None, "midtrain": "pretrain", "base": "midtrain", "sft": "base"}.get(name, "sft")
        if present is not None and parent not in names:
            parent = None
        reward = None
        if method(name) in ("ppo", "grpo") and source(name):
            reward = "reward_" + source(name)
        nodes.append(
            {
                "id": name,
                "label": label(name),
                "method": method(name),
                "source": source(name),
                "parent": parent,
                "reward": reward,
                "kind": "reward" if name.startswith("reward_") else "weights",
            }
        )
    return nodes


# ---------------------------------------------------------------- loading


class Run:
    """Read-only view of one run directory."""

    def __init__(self, root):
        self.root = Path(root)
        if not (self.root / "manifest.json").is_file():
            raise FileNotFoundError(f"{self.root} has no manifest.json; is it a run directory?")
        self.manifest = self.json("manifest.json")
        self._cache = {}
        self.warnings = []

    def path(self, rel):
        return self.root / rel

    def has(self, rel):
        return (self.root / rel).exists()

    def json(self, rel):
        p = self.root / rel
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as f:
                return json.load(f)
        return json.loads(p.read_text(encoding="utf-8"))

    def cached(self, rel):
        """Parse a large file once per Run (traces are read for every traced prompt)."""
        if rel not in self._cache:
            self._cache[rel] = self.json(rel)
        return self._cache[rel]

    def jsonl(self, rel):
        out = []
        for line in (self.root / rel).read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # the last line of a live run may still be half written
        return out

    @property
    def config(self):
        return self.manifest.get("config", {})

    @property
    def size(self):
        """'2.7b', '275m' or the model name, from the manifest."""
        name = self.manifest.get("model", "").lower()
        m = re.search(r"(\d+(?:\.\d+)?[mb])", name)
        return m[1] if m else name

    @property
    def policies(self):
        """Trained policies present in this run, from the blind key, summary or stage folders."""
        found = set()
        if self.has("key.json"):
            found.update(self.json("key.json").values())
        if self.has("summary.json"):
            found.update(k for k in self.json("summary.json") if not k.startswith("reward_"))
        if not found:
            found.update(p for p in POLICIES if self.has(f"{p}/complete.json"))
        return ordered(found, POLICIES)


# ---------------------------------------------------------------- numbers


def r(x, digits=4):
    """Round floats for compact JSON; leave everything else alone. NaN and inf become None."""
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        if x != 0 and abs(x) < 10**-digits:
            return float(f"{x:.2g}")  # keep tiny p-values and probabilities readable
        return round(x, digits)
    if isinstance(x, (np.floating,)):
        return r(float(x), digits)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (list, tuple)):
        return [r(v, digits) for v in x]
    if isinstance(x, np.ndarray):
        return r(x.tolist(), digits)
    if isinstance(x, dict):
        return {k: r(v, digits) for k, v in x.items()}
    return x


def estimate(delta, seed=16029, draws=10000):
    """Mean and 95% percentile interval over items, matching the mechanics report recipe."""
    x = np.asarray(delta, dtype=float)
    if not len(x):
        return None
    draw = np.random.default_rng(seed).integers(len(x), size=(draws, len(x)))
    lo, hi = np.percentile(x[draw].mean(1), [2.5, 97.5])
    return [float(x.mean()), float(lo), float(hi)]


def classical_mds(cos):
    """Two-dimensional embedding of directions from a cosine matrix.

    Uses the angular distance d = arccos(cos) so orthogonal updates sit apart and
    aligned ones sit together. Returns coordinates scaled to [-1, 1] and the share of
    variance the two axes keep, which the view prints so nobody over-reads the picture.
    """
    c = np.clip(np.asarray(cos, dtype=float), -1.0, 1.0)
    d = np.arccos(c)
    n = len(d)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (d**2) @ j
    vals, vecs = np.linalg.eigh(b)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    pos = np.clip(vals[:2], 0, None)
    xy = vecs[:, :2] * np.sqrt(pos)
    scale = np.abs(xy).max() or 1.0
    total = np.clip(vals, 0, None).sum()
    kept = float(pos.sum() / total) if total else 0.0
    return (xy / scale).tolist(), kept


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dumps(obj)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))
