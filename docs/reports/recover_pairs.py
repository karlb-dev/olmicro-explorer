"""Recover aggregate correction transitions from the original blinded reviews.

Optional. Takes the private run directory, verifies it against the public release,
then writes only 2-by-2 counts to stdout. Requires PYTHONPATH=src.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from olmicro_explorer.labs.research.replication_review import MODELS, aggregate


def recover(folder):
    data = Path(__file__).resolve().parents[2] / "runsets/results/replications.json"
    result = {}
    for run in json.loads(data.read_bytes())["runs"]:
        seed = str(run["seed"])
        root = folder / f"review-{seed}"
        # The normal aggregator validates the key, original rubric and ratings.
        verified = aggregate(root, MODELS)
        if verified["review"] != run["review"]:
            raise ValueError("Different evaluation panel")
        key = json.loads((root / "key.json").read_bytes())
        prompts = {
            str(r["id"]): r["probe_idx"]
            for r in map(json.loads, (root / "review.jsonl").read_text().splitlines())
        }
        result[seed] = {}
        for judge in MODELS:
            public = run["judges"][judge]
            check = verified["judges"][judge]
            if public["ratings"] != check["ratings"] or any(
                public["cells"][arm]["counts"] != cell["counts"]
                or public["cells"][arm].get("pairs") != cell.get("pairs")
                for arm, cell in check["cells"].items()
            ):
                raise ValueError("Ratings or SFT transition mismatch")
            ratings = json.loads(
                (root / "judges" / judge / "ratings.json").read_bytes()
            )
            result[seed][judge] = {}
            for size in ("big", "small"):
                human, ai = [
                    {
                        prompts[i]: ratings[i] == "correct"
                        for i, k in key.items()
                        if k == f"{size}/dpo_{source}"
                    }
                    for source in ("human", "ai")
                ]
                if len(human) != 250 or human.keys() != ai.keys():
                    raise ValueError("Unpaired prompts")
                table = np.zeros((2, 2), dtype=int)
                for item, value in human.items():
                    table[int(value), int(ai[item])] += 1
                result[seed][judge][size] = table.tolist()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(recover(p.parse_args().folder), indent=2))
