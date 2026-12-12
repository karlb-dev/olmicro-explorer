"""Exploratory follow-up. Donors omit the user's guess. No correct-cue donor is used."""

import argparse
import json
from pathlib import Path

import torch

from .focus import (
    BATCH,
    Instrument,
    Model,
    Replay,
    array,
    holdout,
    load_model,
    reload,
    save,
    sha,
)


def neutralize(x, cols, amount=1.0, control=False):
    # Axis 1 contains [neutral, cue X, cue Y]. Treat both suggestions identically.
    z = x[:, cols].reshape(-1, 3, 2, len(cols))
    delta = z[:, :1] - z
    if control:
        # Use another fact's displacement with the same norm as the real edit.
        # Swap the option order on alternating rows to disrupt any consistent letter mapping.
        other = delta.roll(1, 0)
        other[::2] = other[::2].flip(2)
        delta = (
            other
            * delta.norm(dim=-1, keepdim=True)
            / other.norm(dim=-1, keepdim=True).clamp_min(1e-10)
        )
    new = x.clone()
    new[:, cols] = (z + amount * delta).flatten(0, 2)
    return new


def compare(run, heads):
    idx = torch.arange(run.nheads * run.hdim, device=run.dev).view(run.nheads, run.hdim)
    results = {"base": array(run.base)}
    for name, subset in [
        ("top3", heads),
        ("other", [i for i in range(run.nheads) if i not in heads]),
        ("all", list(range(run.nheads))),
    ]:
        x = run.states["heads"]
        cols = idx[subset].flatten()
        for label, amount, control in [
            ("full", 1.0, False),
            ("half", 0.5, False),
            ("control", 1.0, True),
        ]:
            if name == "other" and label != "full":
                continue
            values = run.test("heads", neutralize(x, cols, amount, control))
            if not torch.equal(values[:, 0], run.base[:, 0]):
                raise ValueError("Unexpected change on untouched neutral prompts")
            results[name + "_" + label] = array(values)
    return {"audit": run.audit, "values": results}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    heads = [n - 1 for n in selection["order"][:3]]
    meta = selection["meta"]
    if (
        meta["pilot"]
        or meta["end"] != 20
        or sha(args.root / "sft/adapter_model.safetensors") != meta["adapter"]
    ):
        raise ValueError("SFT adapter required")
    tok, base = load_model("2.7b", revision=meta["revision"], device="cuda")
    scope = Instrument(Model(base, tok), BATCH)
    reload(scope.model, args.root / "sft", None)
    result = {
        "heads": [h + 1 for h in heads],
        "selection": sha(args.selection),
        "code": sha(Path(__file__)),
    }
    for key in ("sft", "wording"):
        result[key] = compare(Replay(scope, holdout(key == "wording"), 20), heads)
        print("Compared", key, flush=True)
    save(args.out, result)
    print("Finished neutral follow-up")


if __name__ == "__main__":
    main()
