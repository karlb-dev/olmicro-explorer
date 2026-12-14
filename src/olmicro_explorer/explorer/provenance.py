"""Public research data contract. Keep this module standard-library only."""

import json
import re
from hashlib import sha256

from . import experiments

REVISION = "907cc8df7230aec578f47ac82901ee528d2b6cea"
PACKS = {
    "colab-3b--seed-1337": {
        "behavior": "7aa9dc735b2aa12a983700288520309d556e5732481cd1d760ae7b6ee79b7245",
        "research": "23a91bfcc3087414e3e45f5cc60e05dd77f27bff7432e1b322f1643e38d9760d",
    },
    "comparison-275m": {
        "behavior": "662df6967520a5c6af53a109c44a3c1a7c6b1fea12aea1807073d68b1d554fe8",
        "research": "bcb0047c9d7dff28447d2a383008e0e6b90cc31e7347c741e87afb88dda6e3ae",
    },
}


def verify(site, meta):
    """Reassemble the two reviewed packs, preserving their original JSON order."""
    p = meta["provenance"]
    if (
        p.get("packs") != PACKS
        or p.get("snapshot") != REVISION
        or not re.fullmatch(r"[0-9a-f]{40}|main", p.get("commit", ""))
        or meta["set"]["id"] != "olmicro-research"
        or [r["id"] for r in meta["runs"]] != list(PACKS)
    ):
        raise ValueError("Unexpected research provenance")
    for rid, expected in PACKS.items():
        data = site / "data" / rid
        if (
            sha256((data / "behavior.json").read_bytes()).hexdigest()
            != expected["behavior"]
        ):
            raise ValueError(f"Behavior changed for {rid}")
        if sha256((data / "compare.json").read_bytes()).hexdigest() != p.get(
            "comparison"
        ):
            raise ValueError(f"Comparison data changed for {rid}")
        if meta.get("appVersion") in (5, 6):
            if sha256((data / "answers.json").read_bytes()).hexdigest() != p.get("answers"):
                raise ValueError(f"Answer lab data changed for {rid}")
        if meta.get("appVersion") in (4, 5, 6):
            if sha256((data / "methods.json").read_bytes()).hexdigest() != p.get("methods"):
                raise ValueError(f"Methods data changed for {rid}")
        raw = reassemble(data, rid, p["order"][rid])
        if sha256(raw).hexdigest() != expected["research"]:
            raise ValueError(f"Experiment data changed for {rid}")


def reassemble(data, rid, keys):
    """Recover the byte stream checked against the historical pack digest."""
    cat = json.loads((data / "catalog.json").read_bytes())
    pack = {}
    for tab in cat["experiments"]:
        if tab not in experiments.PANELS:
            raise ValueError(f"Unknown experiment {tab}")
        obj = json.loads((data / f"research-{tab}.json").read_bytes())
        if experiments.payload(obj, tab) != obj:
            raise ValueError(f"Unexpected fields in {rid}/{tab}")
        for k, v in obj.items():
            if pack.setdefault(k, v) != v:
                raise ValueError(f"Inconsistent {k} in {rid}/{tab}")
    if (
        len(keys) != len(pack)
        or set(keys) != pack.keys()
        or experiments.tabs(pack) != cat["experiments"]
    ):
        raise ValueError(f"Incomplete pack for {rid}")
    return json.dumps(
        {k: pack[k] for k in keys},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
