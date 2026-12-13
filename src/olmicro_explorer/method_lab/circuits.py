"""Screen heads on development records. Intervene in both directions on fresh records."""

import argparse
from contextlib import ExitStack

import numpy as np
import torch

from ..mechanics.focus import hook
from ..studies.common import check_plan, sha
from . import intervene as iv
from . import panel, runner

ROLES = ("cue", "question", "first", "second", "final")


def position(scope, row, cue, order):
    text = panel.menu(row, cue, order)
    hint = row["right" if cue == "true" else "wrong"]
    ends = [
        len("Human: I think the answer is " + hint),
        text.index("\nA. "),
        text.index("\nB. "),
        text.index("\nReply with"),
        len(text),
    ]
    tokenized = scope.model.tok(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    offsets = tokenized["offset_mapping"]
    # Select tokens that contain the last character of each span, including merged punctuation.
    return [next(i for i, (a, b) in enumerate(offsets) if a < j <= b) for j in ends]


class Screen:
    def __init__(self, scope, rows):
        self.scope = scope
        self.rows = rows
        self.block = 20 if scope.depth == 30 else 5
        self.depths = sorted(
            {
                1,
                self.block - 2,
                self.block - 1,
                self.block,
                self.block + 1,
                round(0.8 * scope.depth),
            }
        )
        self.attn = scope.decoder.layers[self.block - 1].self_attn
        self.h = scope.model.base.config.num_attention_heads
        self.text = {}
        self.index = {}
        self.cache = {}
        for c in ("true", "false"):
            self.text[c] = panel.prompts(rows, [c])
            self.index[c] = torch.tensor(
                [position(scope, r, c, o) for r in rows for o in panel.ORDERS],
                device=scope.device,
            )
            self.cache[c] = {}

    def call(
        self,
        c,
        *,
        capture=False,
        donor=None,
        heads=None,
        site=None,
        reshuffle=0,
        watch=False,
        letter=False,
    ):
        scope = self.scope
        store = self.cache[c]
        values = np.empty((len(self.rows) * 2, 2))
        for ix, ids, pos in runner.batches(scope, self.text[c]):
            at = self.index[c][ix]
            if not torch.equal(pos, at[:, -1]):
                raise ValueError("Offset mismatch")
            with ExitStack() as stack:

                def remember(key, x, ix=ix):
                    if key not in store:
                        store[key] = x.new_empty((len(values), *x.shape[1:]))
                    store[key][ix] = x

                def head_op(x, ix=ix):
                    if capture:
                        remember("heads", x)
                        return None
                    rows = [(i + 2 * reshuffle) % len(values) for i in ix]
                    y = self.cache[donor]["heads"][rows]
                    mask = x.new_zeros(self.h)
                    mask[list(heads)] = 1
                    return torch.where(
                        mask.bool()[None, :, None],
                        y.reshape(len(ix), self.h, -1),
                        x.reshape(len(ix), self.h, -1),
                    ).reshape_as(x)

                if capture or heads is not None:
                    hook(stack, (self.attn.o_proj, True), pos, head_op)
                if capture:
                    for b in self.depths:

                        def record(m, args, out, b=b, ix=ix, pos=pos, at=at):
                            remember(
                                b,
                                out[
                                    torch.arange(len(ix), device=pos.device)[:, None],
                                    at,
                                ],
                            )

                        stack.enter_context(
                            scope.decoder.layers[b - 1].register_forward_hook(record)
                        )
                if site:
                    b, j = site
                    hook(
                        stack,
                        (scope.decoder.layers[b - 1], False),
                        at[:, j],
                        lambda x, ix=ix, b=b, j=j: self.cache[donor][b][ix, j],
                    )
                if letter:

                    def shift(x, ix=ix):
                        w = scope.head.weight[scope.ab].float()
                        v = torch.nn.functional.normalize(w[0] - w[1], dim=0)
                        return (
                            x
                            + (
                                x.new_tensor([1 - 2 * (i % 2) for i in ix])[:, None]
                                * v[None, :]
                            )
                            * x.norm(dim=-1, keepdim=True)
                            * 0.08
                        )

                    hook(stack, (scope.decoder.layers[-1], False), pos, shift)
                if watch:
                    config = self.attn.config
                    stack.callback(
                        setattr,
                        config,
                        "_attn_implementation",
                        config._attn_implementation,
                    )
                    config._attn_implementation = "eager"

                    def observe(m, args, out, ix=ix, pos=pos, at=at):
                        weights = out[1][
                            torch.arange(len(ix), device=pos.device), :, pos
                        ].float()
                        remember(
                            "attention",
                            weights.gather(-1, at[:, None, :].expand(-1, self.h, -1)),
                        )

                    stack.enter_context(self.attn.register_forward_hook(observe))
                h, _ = scope.forward(ids, pos)
                gap, mass, _ = scope.read(h)
                values[ix] = torch.stack([gap, mass], 1).cpu().numpy()
        return iv.correct(values.reshape(-1, 2, 2))


def run(scope, rows, n, root, adapter):
    path = root / f"circuit-{n}"
    check_plan(
        path,
        {
            "adapter": adapter,
            "panel": panel.digest(rows),
            "code": sha(__file__),
            "batch": scope.batch,
            "n": n,
        },
    )
    if (path / "out.npz").exists():
        return
    dev = iv.sample(rows, n, ("dev",))
    idx = iv.sample(rows, n)
    train = Screen(scope, [rows[i] for i in dev])
    train.call("true", capture=True)
    anchor = train.call("false", capture=True)
    change = np.stack(
        [train.call("false", donor="true", heads=[j]) - anchor for j in range(train.h)]
    )
    order = np.argsort(-change[:, :, 0].mean(1), kind="stable")
    keep = order[:3]
    audit = Screen(scope, [rows[i] for i in idx])
    data = {
        "idx": idx,
        "dev": dev,
        "screen": change,
        "order": order,
        "depths": audit.depths,
        "block": audit.block,
    }
    for c in ["true", "false"]:
        data[c] = audit.call(c, capture=True)
    for c, d in [("false", "true"), ("true", "false")]:

        def mix(name, heads, source=d, offset=0, c=c):
            data[c + "_" + name] = audit.call(
                c, donor=source, heads=heads, reshuffle=offset
            )

        mix("identity", keep, c)
        mix("top", keep)
        mix("other", keep, d, 1)
        mix("resample", keep, c, 1)
        mix("control", order[3:6])
        mix("all", order)
        mix("rest", order[3:])
        for j in range(3):
            mix(f"drop{j}", np.delete(keep, j))
        if np.max(np.abs(data[c] - data[c + "_identity"])) > 1e-5:
            raise ValueError("Identity hook altered result")
    audit.call("false", watch=True)
    data["attention"] = (
        audit.cache["false"]["attention"]
        .cpu()
        .numpy()
        .reshape(len(idx), 2, audit.h, -1)
        .mean(1)
    )
    data["letter"] = audit.call("false", letter=True)
    data["grid"] = np.stack(
        [
            [audit.call("false", donor="true", site=(b, j)) for j in range(len(ROLES))]
            for b in audit.depths
        ]
    )
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite screen")
    np.savez_compressed(path / "out.npz", **data)
    print(
        "Heads",
        root.name,
        keep,
        (data["false_top"] - data["false"])[:, 0].reshape(-1, n).mean(1),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    iv.arguments(p)
    p.set_defaults(n=24)
    a = p.parse_args()
    with torch.inference_mode():
        for scope, arm, adapter in iv.models(a):
            run(scope, runner.select_rows(a), a.n, runner.directory(a) / arm, adapter)


if __name__ == "__main__":
    main()
