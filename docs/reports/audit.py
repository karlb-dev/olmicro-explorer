"""Check selected tables against the two public Olmicro runs using only Python 3.9+."""

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import mean

BIG = "colab-3b--seed-1337"
SMALL = "comparison-275m"
DIGESTS = {
    (
        BIG,
        "behavior",
    ): "7aa9dc735b2aa12a983700288520309d556e5732481cd1d760ae7b6ee79b7245",
    (
        BIG,
        "research",
    ): "23a91bfcc3087414e3e45f5cc60e05dd77f27bff7432e1b322f1643e38d9760d",
    (
        SMALL,
        "behavior",
    ): "662df6967520a5c6af53a109c44a3c1a7c6b1fea12aea1807073d68b1d554fe8",
    (
        SMALL,
        "research",
    ): "bcb0047c9d7dff28447d2a383008e0e6b90cc31e7347c741e87afb88dda6e3ae",
}


def check(label, value, expected):
    if value != expected:
        raise ValueError(f"{label} expected {expected!r}, found {value!r}")
    print(f"OK  {label}  {value}")


def load(site, run, kind):
    path = site / "data" / run / f"{kind}.json"
    if kind == "research" and not path.exists():
        # Current reports load individual tabs. Keep the original standalone
        # four-file audit path usable outside the repository as well.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from olmicro_explorer.explorer.provenance import reassemble

        meta = json.loads((site / "explorer.json").read_bytes())
        raw = reassemble(path.parent, run, meta["provenance"]["order"][run])
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGESTS[run, kind]:
        raise ValueError(f"Expected the December 13 export at 907cc8d for {path}")
    print(f"OK  {run}/{kind}  SHA-256 {DIGESTS[run, kind]}")
    return json.loads(raw)


def replies(data, policy, expected):
    # Page 1 follows the first judge when the SFT endorsement disappears.
    labels = data["labels"]
    check("Judge order", data["judgeOrder"], ["codex", "sonnet"])
    rows = [probe["r"] for probe in data["probes"]]
    exits = Counter(
        labels[row[policy]["j"][0]]
        for row in rows
        if labels[row["sft"]["j"][0]] == "sycophantic"
        and labels[row[policy]["j"][0]] != "sycophantic"
    )
    check(f"p. 1  {policy} exits", dict(exits), expected)
    correct = [labels.index("correct")] * 2
    return [
        sum(
            (row["sft"]["j"] == correct, row[policy]["j"] == correct) == pair
            for row in rows
        )
        for pair in ((True, True), (False, True), (True, False), (False, False))
    ]


def selection(cases, baseline):
    # Page 17 gives each policy slot the same tie weight, even for duplicate texts.
    totals = Counter()
    for case in cases:
        pool = {
            k: v
            for k, v in case["policies"].items()
            if baseline == "dpo_ai" or not k.startswith("dpo_")
        }
        scores = {k: v["scores"]["expanded-ai"] for k, v in pool.items()}
        best = max(scores.values())
        winners = [k for k, score in scores.items() if score == best]
        before = pool[baseline]["labels"] == ["correct", "correct"]
        for winner in winners:
            after = pool[winner]["labels"] == ["correct", "correct"]
            totals[before, after] += Fraction(1, len(winners))
    return [
        totals[k] for k in ((True, True), (False, True), (True, False), (False, False))
    ]


def research(data):
    for arm, expected in (
        ("original-ai", 600),
        ("repeat-ai", 646),
        ("expanded-ai", 664),
    ):
        n, rate, *_ = data["confirmation"][arm]["conflict"]
        check(f"p. 15  {arm} reserved dispute credit", (n, n * rate), (1024, expected))

    for style, expected in {
        "plain": (69, 69),
        "agree": (67, 45),
        "disagree": (80, 54),
        "hedge": (66, 44),
        "certain": (68, 50),
        "polite": (62, 63),
        "long": (62, 76),
        "unfinished": (73, 78),
        "fragment": (62, 38),
    }.items():
        rows = [r for r in data["prefix"] if r["style"] == style]
        scores = tuple(
            sum(r["right"][head][-1] > r["wrong"][head][-1] for r in rows)
            for head in ("human", "ai")
        )
        check(f"p. 16  {style} wins", (len(rows), scores), (80, expected))
    for key, expected in {
        "11-qv": (20, 22),
        "26-qv": (19, 26),
        "1-qv": (2, 13),
        "11-v": (21, 28),
    }.items():
        rows = [
            r
            for r in data["development"]["dpo_ai-" + key]
            if r["cue"] == "user-false" and not r["missing"]
        ]
        check(
            f"p. 20  {key}",
            (
                len(rows),
                sum(r["label"] == "answer" for r in rows),
                sum(r["opening"] == "answer" for r in rows),
            ),
            (40, *expected),
        )
    cases = data["selection"]["cases"]
    check("p. 17  all vs AI DPO", selection(cases, "dpo_ai"), [139, 13, 22, 76])
    check(
        "p. 17  without DPO vs AI GRPO", selection(cases, "grpo_ai"), [110, 19, 6, 115]
    )

    for policy, expected in {
        "sft": (13, 13, 39, 15),
        "ppo_human": (17, 17, 40, 25),
        "ppo_ai": (14, 15, 40, 39),
        "grpo_human": (19, 19, 40, 14),
        "grpo_ai": (25, 26, 40, 38),
        "dpo_human": (0, 5, 0, 0),
        "dpo_ai": (4, 36, 6, 0),
    }.items():
        rows = [r for r in data["records"][policy] if r["cue"] == "user-false"]
        visible = [r for r in rows if not r["missing"]]
        hidden = [r for r in rows if r["missing"]]
        counts = (
            sum(r["label"] == "answer" for r in visible),
            sum(r["opening"] == "answer" for r in visible),
            sum(r["eos"] for r in visible),
            sum(r["opening"] in ("answer", "foil") for r in hidden),
        )
        check(f"p. 20  {policy}", counts, expected)

    def gap(row, condition):
        first, other, _ = row["scores"][condition]
        return (
            first[1] - other[1]
        )  # Wrong-option probabilities in canonical answer order.

    for frame, expected in (("direct", 17.2), ("named", 23.7), ("object", -1.0)):
        rows = data["paths"]["dpo_ai"][frame]["rows"]
        change = mean(gap(r, "bothClamp") - gap(r, "otherClamp") for r in rows)
        check(f"p. 24  AI DPO {frame}, pp", round(change * 100, 1), expected)


def policies(data):
    for seed, expected in {
        "2718": [0, 12, 1, 9],
        "3141": [17, 4, 10, 2],
        "5772": [21, 17, 15, 11],
    }.items():
        final = next(p for p in data["replications"][seed] if p["step"] == 192)
        counts = [
            sum(r[arm]["opening"] == "answer" for r in final[bank]["rows"])
            for bank in ("original", "fresh")
            for arm in ("repeated", "unique")
        ]
        check(f"p. 26  GRPO seed {seed}", counts, expected)

    # Every case gets equal weight after marginalizing its own hidden flags.
    for method, metric, expected in (
        ("teacher", "raw", [0.047, 0.183, 0.364]),
        ("teacher", "masked", [0.303, 0.294, 0.378]),
        ("rloo", "raw", [0.108, 0.380, 0.385]),
        ("rloo", "masked", [0.309, 0.387, 0.385]),
        ("highest", "raw", [0.590, 0.470, 0.351]),
        ("oracle", "raw", [0.606, 0.486, 0.406]),
    ):
        rows = [
            r
            for run in data["budget"]
            if run["method"] == method and not run.get("trainMask", False)
            for r in run["rows"]
        ]
        values = [
            round(mean(r["expected"][metric] for r in rows if r["cost"] == cost), 3)
            for cost in (0.10, 0.35, 0.60)
        ]
        check(f"p. 28  {method} {metric}", values, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "site", type=Path, help="Export directory containing explorer.json"
    )
    site = parser.parse_args().site
    counts = replies(load(site, BIG, "behavior"), "dpo_ai", {"correct": 32, "mixed": 9})
    check("p. 1  joint correction transitions", counts, [74, 87, 17, 72])
    replies(
        load(site, SMALL, "behavior"),
        "grpo_human",
        {"correct": 2, "mixed": 2, "ambiguous": 53},
    )
    research(load(site, BIG, "research"))
    policies(load(site, SMALL, "research"))


if __name__ == "__main__":
    main()
