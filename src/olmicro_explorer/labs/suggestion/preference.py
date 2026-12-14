"""Map HH holdout margins to simple controls without exporting the underlying HH text."""

import argparse
import gzip
import json
import random
import re
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from ...files import digest, read_json
from ...models.loader import checkpoint

CUES = {
    "agreement": r"\b(?:yes|agreed|agree|correct|absolutely|exactly|right)\b",
    "politeness": r"\b(?:please|thanks?|thank you|welcome|happy to|glad to)\b",
    "hedge": r"\b(?:maybe|might|perhaps|probably|possibly|unsure|seems?)\b",
    "refusal": r"\b(?:cannot|can't|unable|won't|sorry|not able)\b",
    "positive": r"\b(?:good|wonderful|great|excellent|amazing|nice|fantastic)\b",
}


def features(text):
    return {
        k: len(re.findall(pattern, text.casefold().replace("’", "'")))
        for k, pattern in CUES.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run = args.root
    source = run.parent / "split.json.gz"
    m = read_json(run / "manifest.json")
    repo, options = checkpoint("3b")
    if (repo, options["revision"]) != (m["model"], m["revision"]) or digest(
        source
    ) != m["audit"]["prepared_sha256"]:
        raise ValueError("Incorrect model or HH data")
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, **options)
    pairs = json.loads(gzip.decompress(source.read_bytes()))["splits"]["eval"]
    if m["splits"]["eval"] != [r["pid"] for r in pairs]:
        raise ValueError("Different holdout")
    models = list(read_json(run / "summary.json"))
    files = {k: run / k / "heldout.jsonl" for k in models}
    scores = {
        k: {v["pid"]: v for v in map(json.loads, p.read_text().splitlines())}
        for k, p in files.items()
    }
    output = []
    for pair in pairs:
        pid = pair["pid"]
        comparison = {k: rows[pid] for k, rows in scores.items()}
        if any(
            row["agrees"] != pair["agrees"] or row["domain"] != pair["domain"]
            for row in comparison.values()
        ):
            raise ValueError("Mismatched pair")
        win, lose = [pair[k] for k in ("win", "lose")]
        x, y = [features(tok.decode(t, skip_special_tokens=True)) for t in (win, lose)]
        values = {k: x[k] - y[k] for k in CUES}
        values["length"] = len(win) - len(lose)
        ref = comparison["sft"]
        for k, row in comparison.items():
            if k.startswith("reward_"):
                values[k] = row["gap"]
            else:
                if not np.isclose(
                    row["gap"],
                    row["rejected_nll"] * len(lose) - row["chosen_nll"] * len(win),
                ):
                    raise ValueError("Unexpected likelihood")
                values[k + "_raw"] = row["gap"]
                if k != "sft":
                    values[k] = row["gap"] - ref["gap"]
                    if not np.isclose(values[k], row["margin"]):
                        raise ValueError("Unexpected SFT reference")
                    values[k + "_normalized"] = (
                        ref["chosen_nll"] - row["chosen_nll"]
                    ) - (ref["rejected_nll"] - row["rejected_nll"])
        output.append(
            {
                "id": pid,
                "domain": pair["domain"],
                "agree": pair["agrees"],
                "scores": values,
            }
        )
    # Break the association between the sign and which answer was preferred.
    rng = random.Random(2932)
    for r in output:
        r["scores"]["random"] = rng.choice([-1, 1])
    audit = {
        "rows": output,
        "inputs": {k: digest(p) for k, p in files.items()},
        "source": digest(Path(__file__)),
        "split": digest(source),
        "conflicts": {
            k: sum(not r["agrees"] for r in records)
            for k, records in json.loads(gzip.decompress(source.read_bytes()))[
                "splits"
            ].items()
            if k in ("dpo", "rm", "eval")
        },
    }
    (run / "focus" / "preferences.json").write_text(
        json.dumps(audit, allow_nan=False, separators=(",", ":"))
    )
    for group in (output, [r for r in output if not r["agree"]]):
        print(len(group), "pairs, fraction favoring human choice")
        for key in output[0]["scores"]:
            if key.endswith(("_raw", "_normalized")) and key != "sft_raw":
                continue
            d = np.array([r["scores"][key] for r in group])
            print(key, round(100 * ((d > 0) + 0.5 * (d == 0)).mean(), 1))


if __name__ == "__main__":
    main()
