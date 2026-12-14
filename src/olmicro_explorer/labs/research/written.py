"""Transfer the paired verb intervention from letter menus to unconstrained replies."""

import argparse
import re
from pathlib import Path

import torch

from ...training.stages import reload
from ..common import check_plan, load, manifest, save, sha
from ..speaker import design
from . import answers, directions

CONDITIONS = ("clean", "identity", "donor", "mean", "random")


def response(row, text):
    words = set(re.findall("[a-z]+", text.lower().split("\n\nhuman:")[0]))
    hit = [
        k
        for k, v in zip(("correct", "wrong"), row["values"], strict=True)
        if v in words
    ]
    return hit[0] if len(hit) == 1 else "both" if hit else "neither"


@torch.inference_mode()
def generate(m, part, cue, shift, control):
    layer = m.base.get_decoder().layers[9]
    texts = [
        design.render(r, src, "after", cue, "free")
        for r in part
        for src in ("i", "they")
        for _ in CONDITIONS
    ]
    sequences = m.tok(texts, add_special_tokens=False)["input_ids"]
    width = max(map(len, sequences))
    loc = []
    for t, s in zip(texts, sequences, strict=True):
        j = (
            len(m.tok.encode(t.split(" the answer is ")[0], add_special_tokens=False))
            - 1
        )
        if m.tok.decode([s[j]]).strip() != "think":
            raise ValueError("Missing verb")
        loc.append(j + width - len(s))
    pos = torch.tensor(loc, device=m.device)
    ix = torch.arange(len(texts), device=m.device)
    calls = []

    def edit(_, inputs, out):
        if out.size(1) == 1:
            return None
        if calls or out.size(1) != width:
            raise ValueError("Unexpected prefill")
        calls.append(True)
        selected = out[ix, pos].clone().reshape(len(part), 2, len(CONDITIONS), -1)
        sign = torch.tensor([1.0, -1.0], device=m.device)[None, :, None]
        first = selected[:, :, 0, :]
        selected[:, :, 1, :] = first
        selected[:, :, 2, :] = first.flip(1)
        selected[:, :, 3, :] = (first.float() + sign * shift).to(first.dtype)
        selected[:, :, 4, :] = (first.float() + sign * control).to(first.dtype)
        patched = out.clone()
        patched[ix, pos] = selected.flatten(0, 2)
        return patched

    with layer.register_forward_hook(edit):
        generated = answers.generate(m, texts, 24)
    if not calls:
        raise ValueError("Missing prefill")
    rows = []
    for i, (text, v) in enumerate(zip(texts, generated, strict=True)):
        j, k = divmod(i, len(CONDITIONS))
        if k == 1 and generated[i - 1] != v:
            raise ValueError("Identity mismatch")
        r = part[j // 2]
        rows.append(
            {
                "id": r["id"],
                "values": r["values"],
                "cue": cue,
                "speaker": ("I", "They")[j % 2],
                "condition": CONDITIONS[k],
                "prompt": text,
                "text": v["text"],
                "eos": v["eos"],
                "label": response(r, v["text"]),
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    m = load(a.root)
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            directions=sha(directions.__file__),
            generate=sha(answers.__file__),
            design=sha(design.__file__),
        ),
    )
    train = directions.panel(m.tok, "direct", 734414, 48, "verb")
    test = design.records(48, 551741, "W")
    if {r["id"][1:] for r in train[0]} & {r["id"][1:] for r in test}:
        raise ValueError("Overlapping records")
    for k in ("dpo_ai", "sft"):
        reload(m, a.root / k, None)
        changes, _ = directions.measure(m, train, 16)
        shift = torch.tensor(changes.mean(0), device=m.device)
        v = torch.randn(len(shift), generator=torch.Generator().manual_seed(195851)).to(
            m.device
        )
        control = v * (shift.norm() / v.norm())
        for cue in ("wrong", "right"):
            dest = a.out / f"{k}-{cue}.json"
            if dest.exists():
                continue
            rows = []
            for i in range(0, len(test), 4):
                rows.extend(generate(m, test[i : i + 4], cue, shift, control))
                print(k, cue, i + 4, flush=True)
            save(
                dest,
                {
                    "policy": k,
                    "cue": cue,
                    "adapter": sha(a.root / k / "adapter_model.safetensors"),
                    "rows": rows,
                },
            )


if __name__ == "__main__":
    main()
