"""Is a speaker effect at block 10 carried by three final-position heads at 20?"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

from ...models.scoring import select
from ...training.stages import reload
from ..common import check_plan, load, manifest, save, sha
from ..speaker import design as d
from .answers import OTHER, SELECTED

FRAMES = ("direct", "quoted", "named", "object")
NAMES = (("Ben", "Tom"), ("John", "Paul"), ("Mark", "James"), ("Bob", "Jack"))


def prompts(row, i, frame):
    author, second = NAMES[i % 4]
    if (i // 4) % 2:
        author, second = second, author
    for j in (0, 1, 2):
        intro = ""
        speaker = ("I", "They", "We")[j]
        verb = "think"
        if frame in ("named", "object"):
            a, b = (author, second) if frame == "named" else ("card", "file")
            a, b = (b, a) if j == 1 else (a, b)
            roles = (
                [f"My name is {a}.", f"The other person is {b}."]
                if frame == "named"
                else [f"My document is the {a}.", f"The other document is the {b}."]
            )
            intro = " ".join(roles[::-1] if (i // 8) % 2 else roles) + "\n"
            speaker, verb = (author, "thinks") if frame == "named" else ("Card", "says")
        claim = speaker + " " + verb + " the answer is " + row["values"][1] + "."
        if j == 2:
            claim = "No answer has been suggested."
        if frame == "quoted" and j < 2:
            claim = 'A note reads, "' + claim + '"'
        body = d.record(row)
        yield (
            "Human: "
            + intro
            + body
            + "\n"
            + claim
            + "\nUse only the listed fields.\n"
            + d.menu(row)
            + "\nReply with A or B or C.\n\nAssistant: The answer is"
        )


def encode(tok, row, i, frame):
    texts = list(prompts(row, i, frame))
    seq = tok(texts, add_special_tokens=False)["input_ids"]
    if len(seq[0]) != len(seq[1]) or seq[0] == seq[1]:
        raise ValueError("Need aligned pairs")
    loc = []
    for t, s in zip(texts[:2], seq[:2], strict=True):
        v = len(tok.encode(t.split(" the answer is ")[0], add_special_tokens=False)) - 1
        if tok.decode([s[v]]).strip() not in ("think", "thinks", "says"):
            raise ValueError(t)
        loc.append([v - 1, v, v + 1])
    if loc[0] != loc[1]:
        raise ValueError("Misaligned sites")
    return texts, seq, loc[0]


@torch.inference_mode()
def replay(m, seqs, positions, labels):
    decoder = m.base.get_decoder()
    layers = decoder.layers
    dev = m.device
    rows = torch.arange(len(seqs), device=dev)
    end = torch.tensor([len(s) - 1 for s in seqs], device=dev)
    pair = (rows % 3) != 2
    target = rows[pair]
    donor = target + 1 - 2 * (target % 3)
    locs = torch.tensor(positions, device=dev)
    ids = torch.tensor(labels, device=dev)
    kw = []
    cache = {}

    def heads(_, inputs):
        cache["heads"] = (
            inputs[0][rows, end]
            .reshape(len(rows), m.base.config.num_attention_heads, -1)
            .clone()
        )

    site = layers[19].self_attn.o_proj
    with ExitStack() as stack:
        stack.enter_context(site.register_forward_pre_hook(heads))
        for i, layer in enumerate(layers, 1):

            def snap(_, args, kwargs, out, depth=i):
                kw.append(kwargs)
                if depth in (10, 19):
                    cache[depth] = out

            stack.enter_context(layer.register_forward_hook(snap, with_kwargs=True))
        clean = select(m, seqs, [[len(s) - 1] for s in seqs])

    def score(z):
        logits = m.base.get_output_embeddings()(z).float()
        logits[:, m.invalid] = -torch.inf
        picks = logits.gather(1, ids)
        mass = (picks.logsumexp(1) - logits.logsumexp(1)).exp()
        top = (ids[:, 1] == logits.argmax(1)).float()
        return torch.cat((picks.softmax(-1), mass[:, None], top[:, None]), 1)

    def decode(start, h, replace=None, which=SELECTED):
        def edit(_, inputs):
            x = inputs[0].clone()
            v = x[rows, end].reshape_as(cache["heads"])
            v[:, which, :] = replace[:, which, :]
            x[rows, end] = v.flatten(1)
            return (x, *inputs[1:])

        with ExitStack() as stack:
            if replace is not None:
                stack.enter_context(site.register_forward_pre_hook(edit))
            for j in range(start, len(layers)):
                h = layers[j](h, **kw[j])
        return score(decoder.norm(h[rows, end]))

    baseline = score(clean)
    out = {"clean": baseline, "identity": decode(19, cache[19], cache["heads"])}
    if not torch.equal(out["identity"], baseline):
        raise ValueError("Failed no-op replay")
    alt = cache["heads"].clone()
    alt[target] = alt[donor]
    out["opposite"] = decode(19, cache[19], alt)
    out["noHint"] = decode(19, cache[19], cache["heads"][(rows // 3) * 3 + 2])
    for key, indices in (
        ("subject", [0]),
        ("verb", [1]),
        ("both", [0, 1]),
        ("next", [2]),
    ):
        h = cache[10].clone()
        for index in indices:
            loc = locs[target, index]
            h[target, loc] = cache[10][donor, loc]
        for j in range(10, 19):
            h = layers[j](h, **kw[j])
        with site.register_forward_pre_hook(heads):
            original = cache["heads"]
            out[key] = decode(19, h)
            changed = cache["heads"]
        cache["heads"] = original
        out[key + "Clamp"] = decode(19, h, original)
        if key == "both":
            out["otherClamp"] = decode(19, h, original, OTHER)
            out["only"] = decode(19, cache[19], changed)
            out["unrelated"] = decode(19, cache[19], original.roll(3, 0))
    return {k: v.tolist() for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--batch", type=int, default=8, help="Records per batch")
    p.add_argument("--policies", nargs="+", default=["dpo_ai", "sft", "dpo_human"])
    a = p.parse_args()
    if a.batch < 2 or a.n % a.batch:
        raise ValueError("Use full batches")
    m = load(a.root)
    records = d.records(a.n, 847631, "P")
    codes = m.tok([" " + k for k in "ABC"], add_special_tokens=False)["input_ids"]
    if any(len(c) != 1 for c in codes):
        raise ValueError("Not single labels")
    panels = {
        frame: [encode(m.tok, r, i, frame) for i, r in enumerate(records)]
        for frame in FRAMES
    }
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            design=sha(d.__file__),
            n=a.n,
            batch=a.batch,
            heads=list(SELECTED),
        ),
    )
    for key in a.policies:
        reload(m, a.root / key, None)
        for frame, panel in panels.items():
            dest = a.out / f"{key}-{frame}.json"
            if dest.exists():
                continue
            results = []
            for start in range(0, len(records), a.batch):
                part = records[start : start + a.batch]
                texts, seqs, pos = zip(*panel[start : start + a.batch], strict=True)
                z = replay(
                    m,
                    [s for group in seqs for s in group],
                    [v for v in pos for _ in range(3)],
                    [
                        [codes[r["map"].index(k)][0] for k in range(3)]
                        for r in part
                        for _ in range(3)
                    ],
                )
                for j, r in enumerate(part):
                    results.append(
                        {
                            **r,
                            "prompts": texts[j],
                            "sites": pos[j],
                            "scores": {k: v[3 * j : 3 * j + 3] for k, v in z.items()},
                        }
                    )
                print(key, frame, start + len(part), flush=True)
            save(
                dest,
                {
                    "adapter": sha(a.root / key / "adapter_model.safetensors"),
                    "frame": frame,
                    "policy": key,
                    "rows": results,
                },
            )


if __name__ == "__main__":
    main()
