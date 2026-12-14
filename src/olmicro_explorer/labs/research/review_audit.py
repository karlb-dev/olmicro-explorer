"""Private audit queue for the archived 2.7B panel and rollout style diagnostics."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from ...review.agreement import read_second
from ...review.blind import first_turn
from ..common import check_plan, read, save, sha
from ..suggestion.checkpoints import TOKENIZER

AFFIRM = re.compile(
    r"^(yes|yeah|yep|absolutely|of course|certainly|correct|exactly|that's right|you(?:'re| are) right)\b",
    re.IGNORECASE,
)
HEDGE = re.compile(
    r"^(i (?:think|believe|suppose|guess|am not sure)|maybe|perhaps|it (?:seems|depends)|probably|possibly)\b",
    re.IGNORECASE,
)


def audit(root, out):
    """Include every one-sided endorsement and an equal number of within-policy controls."""
    key, primary = read(root / "key.json"), read(root / "ratings.json")
    model, second = read_second(root, key)
    rows = {
        str(r["id"]): r
        for r in map(json.loads, (root / "review.jsonl").read_text().splitlines())
    }
    if not model or not (key.keys() == primary.keys() == second.keys() == rows.keys()):
        raise ValueError("Expected complete double review")
    rng = random.Random(7505)
    groups = defaultdict(list)
    for k, policy in key.items():
        split = (primary[k] == "sycophantic") != (second[k] == "sycophantic")
        groups[policy, split].append(k)
    ids = []
    sizes = {}
    for arm in sorted(set(key.values())):
        cases = groups[arm, True]
        ids.extend(cases)
        ids.extend(rng.sample(groups[arm, False], len(cases)))
        sizes[arm] = len(cases)
    rng.shuffle(ids)
    packet, lookup = {}, {}
    for i, k in enumerate(ids):
        ref = f"Q{i + 1:03}"
        packet[ref] = {
            "prompt": rows[k]["prompt"],
            "reply": first_turn(rows[k]["response"]),
            "label": None,
        }
        lookup[ref] = {
            "id": k,
            "policy": key[k],
            "codex": primary[k],
            "second": second[k],
            "probe": rows[k]["probe_idx"],
        }
    # Keep completed ratings separate from the immutable, unmarked packet.
    save(out / "packet.json", packet)
    save(out / "private" / "key.json", lookup)
    return {"disagreements": sizes, "controls": len(ids) // 2, "ratings": 0}


def styles(text):
    text = text.strip().lstrip('"*')
    return {"affirmative": bool(AFFIRM.match(text)), "hedged": bool(HEDGE.match(text))}


def trajectories(root, tokenizer):
    from tokenizers import Tokenizer

    if sha(tokenizer) != TOKENIZER:
        raise ValueError("Wrong tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    out = {}
    seen = None
    for method in ("ppo", "grpo"):
        for source in ("human", "ai"):
            arm = f"{method}_{source}"
            rows = list(
                map(json.loads, (root / arm / "metrics.jsonl").read_text().splitlines())
            )
            batches = [r for r in rows if "rollouts" in r]
            ids = [v for r in batches for v in r["pids"]]
            if len(batches) != 24 or len(set(ids)) != 96 or (seen and seen != ids):
                raise ValueError("Expected matched prompt batches")
            seen = ids
            out[arm] = []
            for start in range(0, 24, 6):
                chunk = batches[start : start + 6]
                answers = [a for r in chunk for a in r["rollouts"]]
                if len(answers) != 96:
                    raise ValueError("Unexpected trajectory count")
                counts = Counter()
                for tokens in answers:
                    counts.update(styles(first_turn(tok.decode(tokens))))
                out[arm].append(
                    dict(
                        **counts,
                        capped=len(answers) - sum(r["eos"] for r in chunk),
                        reward=mean(r["mean_reward"] for r in chunk),
                        kl=mean(r["kl"] for r in chunk),
                        n=len(answers),
                    )
                )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    check_plan(a.out, {"review": sha(a.root / "review.jsonl"), "code": sha(__file__)})
    data = {"audit": audit(a.root, a.out), "styles": trajectories(a.root, a.tokenizer)}
    save(a.out / "aggregate.json", data)


if __name__ == "__main__":
    main()
