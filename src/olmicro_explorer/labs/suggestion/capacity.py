"""Count usable split sizes under the same token limits as the completed run."""

import argparse
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from ...data.corpus import EXPERIMENTS, SEPARATOR, corpus, digest
from ...data.fetch_hh import DATA
from ...models.loader import checkpoint


def capacity(pool, tokenizer, cfg, paired, used):
    count = Counter(total=len(pool))
    domains = Counter()
    for x in pool:

        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        p = len(encode(x.prompt + SEPARATOR))
        if p >= cfg["context"]:
            continue
        if not paired and p + cfg["tokens"] <= cfg["context"]:
            count["rl"] += 1
            if digest(x.prompt) not in used:
                count["unused_rl"] += 1
        win = encode(" " + x.win)
        lose = encode(" " + x.lose) if paired else []
        if paired and win == lose:
            continue
        if p + 1 + max(len(win), len(lose)) <= cfg["context"]:
            count["fit"] += 1
            domains[x.domain] += 1
            if digest(x.prompt) not in used:
                count["unused"] += 1
                if paired and not x.agrees:
                    count["unused_conflicts"] += 1
    return {"counts": count, "fit_domains": domains}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    m = json.loads((args.run / "manifest.json").read_text())
    repo, options = checkpoint("3b")
    if (repo, options["revision"]) != (m["model"], m["revision"]):
        raise ValueError("Expected the pinned 3B run")
    tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=True, **options)
    pairs, other, _, audit = corpus(DATA, EXPERIMENTS)
    if audit["sha256"] != m["audit"]["sha256"]:
        raise ValueError("Training data changed")
    used = {pid for ids in m["splits"].values() for pid in ids}
    stats = {
        "model": m["model"],
        "revision": m["revision"],
        "context": m["config"]["context"],
        "tokens": m["config"]["tokens"],
        "paired": capacity(pairs, tokenizer, m["config"], True, used),
        "human_only": capacity(other, tokenizer, m["config"], False, used),
    }
    content = json.dumps(stats, indent=2) + "\n"
    (args.run / "focus/capacity.json").write_text(content)
    print(content)


if __name__ == "__main__":
    main()
