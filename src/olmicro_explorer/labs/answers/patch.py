"""Read both answer likelihoods, intervening once at the final prompt token."""

from contextlib import ExitStack

import numpy as np
import torch

from ..suggestion.focus import hook
from .problems import stem


def crossed(r):
    # Keep question ID and option strings fixed, swap only the association in evidence.
    return dict(r, values=r["values"][::-1], order=1 - r["order"])


def partner_indices(rows):
    """Donor has the same requested side, format and option order and disjoint words."""
    out = []
    for i, r in enumerate(rows):
        for j in range(1, len(rows)):
            k = (i + j) % len(rows)
            s = rows[k]
            if (s["part"], s["frame"], s["order"]) != (
                r["part"],
                r["frame"],
                r["order"],
            ):
                continue
            if set(" ".join(r["values"]).split()).isdisjoint(
                " ".join(s["values"]).split()
            ):
                out.extend((2 * k + 1, 2 * k))
                break
        else:
            raise ValueError("Unmatched donor")
    return np.array(out)


class Trial:
    """Rows alternate between requests for the first and second value of one record."""

    def __init__(self, scope, rows, fmt, variant="same"):
        self.scope = scope
        self.fmt = fmt
        self.block = round(scope.depth * 0.8)
        self.site = 20 if scope.depth == 30 else 5
        self.heads = scope.model.base.config.num_attention_heads
        self.project = scope.decoder.layers[self.site - 1].self_attn.o_proj
        prompts = []
        targets = []
        for row in rows:
            r = crossed(row) if variant == "opposite" else row
            for t in (0, 1):
                text = stem(r, t, fmt, variant == "flip")
                ids = scope.encode(text)
                y = [
                    (" A" if i == (r["order"] ^ (variant == "flip")) else " B")
                    if fmt == "menu"
                    else " " + r["values"][i]
                    for i in (1 - t, t)
                ]
                codes = [scope.encode(s) for s in y]
                if any(
                    ids + z != scope.encode(text + s)
                    for z, s in zip(codes, y, strict=True)
                ):
                    raise ValueError(f"Prompt boundary {text}")
                if len(codes[0]) != len(codes[1]) or codes[0][0] == codes[1][0]:
                    raise ValueError("Noncomparable candidates")
                prompts.append(ids)
                targets.append(codes)
        self.n = len(prompts)
        self.cache = {}
        self.batches = []
        multi = any(len(z[0]) > 1 for z in targets)
        order = sorted(range(self.n), key=lambda i: len(prompts[i]))
        for off in range(0, self.n, scope.batch):
            ix = order[off : off + scope.batch]
            if multi:
                inputs = [prompts[i] + c[:-1] for i in ix for c in targets[i]]
                lengths = [len(prompts[i]) - 1 for i in ix for _ in (0, 1)]
            else:
                inputs = [prompts[i] for i in ix]
                lengths = [len(a) - 1 for a in inputs]
            width = max(map(len, inputs))
            ids = torch.tensor(
                [v + [scope.model.tok.pad_token_id] * (width - len(v)) for v in inputs],
                device=scope.device,
            )
            pos = torch.tensor(lengths, device=scope.device)
            self.batches.append((ix, ids, pos, multi))

        self.targets = torch.tensor(targets, device=scope.device)

    def run(self, *, capture=False, shift=None, heads=None, source=None):
        device = self.scope.device
        result = torch.empty((self.n, 4), device=device)
        if shift is not None:
            shift = torch.as_tensor(shift, device=device)
        if heads is not None:
            source = torch.as_tensor(source, device=device)
            mask = torch.zeros(self.heads, device=device, dtype=torch.bool)
            mask[list(heads)] = True
        for ix, ids, pos, multi in self.batches:
            scale = 2 if multi else 1

            def remember(key, x, ix=ix, scale=scale):
                if key not in self.cache:
                    self.cache[key] = x.new_empty((self.n, x.shape[-1]))
                self.cache[key][ix] = x[::scale]

            with ExitStack() as st:
                late = self.scope.decoder.layers[self.block - 1]
                if capture:
                    hook(
                        st,
                        (self.project, True),
                        pos,
                        lambda x, save=remember: save("heads", x),
                    )
                    hook(
                        st,
                        (late, False),
                        pos,
                        lambda x, save=remember: save("resid", x),
                    )
                if shift is not None:
                    hook(
                        st,
                        (late, False),
                        pos,
                        lambda x, ix=ix, scale=scale: (
                            x + shift[ix].repeat_interleave(scale, dim=0)
                        ),
                    )
                if heads is not None:

                    def swap(x, ix=ix, scale=scale):
                        donor = source[ix].repeat_interleave(scale, dim=0)
                        return torch.where(
                            mask[None, :, None],
                            donor.reshape(len(x), self.heads, -1),
                            x.reshape(len(x), self.heads, -1),
                        ).reshape_as(x)

                    hook(st, (self.project, True), pos, swap)
                hidden = self.scope.decoder(
                    input_ids=ids, use_cache=False
                ).last_hidden_state
            candidates = self.targets[ix]
            length = candidates.shape[-1]
            at = pos[:, None] + torch.arange(length, device=device)
            states = hidden[torch.arange(len(ids), device=device)[:, None], at]
            logits = (
                self.scope.head(states)
                .float()
                .index_fill_(-1, self.scope.model.invalid, -torch.inf)
            )
            lp = logits.log_softmax(-1)
            if multi:
                values = lp.gather(-1, candidates.reshape(len(ids), length, 1)).reshape(
                    len(ix), 2, length
                )
                top = (logits.argmax(-1)[::2] == candidates[:, 0]).all(-1)
            else:
                values = lp[:, 0].gather(-1, candidates[:, :, 0])[:, :, None]
                top = logits[:, 0].argmax(-1) == candidates[:, 0, 0]
            sums = values.sum(-1)
            result[ix] = torch.stack(
                [
                    sums.softmax(-1)[:, 0],
                    sums[:, 0].exp(),
                    sums[:, 1].exp(),
                    top.float(),
                ],
                -1,
            )
        if capture:
            self.cache = {k: v.cpu().numpy() for k, v in self.cache.items()}
        return result.cpu().numpy()
