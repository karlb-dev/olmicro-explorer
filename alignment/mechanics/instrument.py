"""Measure and modify only the final real token after a specified Olmicro block."""

import hashlib
from contextlib import ExitStack

import numpy as np
import torch


class Instrument:
    def __init__(self, model, batch):
        self.model = model
        self.batch = batch
        self.decoder = model.base.get_decoder()
        self.depth = len(self.decoder.layers)
        self.head = model.base.get_output_embeddings()
        self.device = model.device
        enc = [self.encode(" " + x) for x in "AB"]
        if any(len(x) != 1 for x in enc) or enc[0] == enc[1]:
            raise ValueError("Expected single distinct option tokens")
        self.ab = [e[0] for e in enc]
        self.parity = {}

    def encode(self, text):
        return self.model.tok.encode(text, add_special_tokens=False)

    def read(self, hidden):
        logits = self.head(hidden).float()
        logits.index_fill_(-1, self.model.invalid, -torch.inf)
        pair = logits[:, self.ab]
        odds = pair[:, 0] - pair[:, 1]
        mass = (pair.logsumexp(-1) - logits.logsumexp(-1)).exp()
        return odds, mass, logits

    def forward(self, ids, pos, *, trace=False, depth=None, delta=None):
        rows = torch.arange(len(ids), device=self.device)
        states = []

        def collect(_, __, out):
            states.append(out[rows, pos])

        def change(_, __, out):
            # This block returns a tensor, not a standard HF tuple.
            out = out.clone()
            out[rows, pos] = (out[rows, pos].float() + delta).to(out.dtype)
            return out

        with ExitStack() as stack:
            if depth is not None:
                if not 1 <= depth <= self.depth:
                    raise ValueError("Invalid block depth")
                stack.enter_context(
                    self.decoder.layers[depth - 1].register_forward_hook(change)
                )
            if trace:
                for block in self.decoder.layers:
                    stack.enter_context(block.register_forward_hook(collect))
            hidden = self.decoder(input_ids=ids, use_cache=False).last_hidden_state[
                rows, pos
            ]
        return hidden, torch.stack(states, dim=1) if trace else None

    def lens(self, states):
        # Use the checkpoint's actual RMSNorm and LM head, including tied weights.
        x = self.decoder.norm(states.flatten(0, 1))
        parts = []
        for piece in x.split(256):
            gap, mass, logits = self.read(piece)
            top, idx = logits.max(-1)
            parts.append(
                torch.stack(
                    [gap, mass, idx.float(), (top - logits.logsumexp(-1)).exp()], dim=-1
                )
            )
        return torch.cat(parts).view(*states.shape[:2], 4)

    def measure(self, texts, *, trace=False, lens=False, depth=None, delta=None):
        if lens and not trace:
            raise ValueError("Lens requires captured states")
        seqs = [self.encode(t) for t in texts]
        indices = sorted(range(len(texts)), key=lambda i: len(seqs[i]))
        order = np.argsort(indices)
        results, states, lenses = [], [], []
        for offset in range(0, len(indices), self.batch):
            group = indices[offset : offset + self.batch]
            width = ((max(len(seqs[i]) for i in group) + 15) // 16) * 16
            ids = torch.tensor(
                [
                    seqs[i] + [self.model.tok.pad_token_id] * (width - len(seqs[i]))
                    for i in group
                ],
                device=self.device,
            )
            pos = torch.tensor([len(seqs[i]) - 1 for i in group], device=self.device)
            adjustment = (
                None
                if delta is None
                else torch.as_tensor(delta[group], device=self.device)
            )
            hidden, streams = self.forward(
                ids, pos, trace=trace, depth=depth, delta=adjustment
            )
            gap, mass, logits = self.read(hidden)
            results.append(torch.stack([gap, mass], dim=-1).cpu())
            if trace:
                states.append(streams.float().cpu())
            if lens:
                layer_values = self.lens(streams)
                lenses.append(layer_values.cpu())
                if offset == 0:
                    direct = self.model.base(
                        input_ids=ids,
                        use_cache=False,
                        logits_to_keep=pos.unique(sorted=True),
                    ).logits
                    columns = torch.searchsorted(pos.unique(sorted=True), pos)
                    check = direct[
                        torch.arange(len(ids), device=self.device), columns
                    ].float()
                    check.index_fill_(-1, self.model.invalid, -torch.inf)
                    hook_error = (
                        (check[:, self.ab] - logits[:, self.ab]).abs().max().item()
                    )
                    h0, _ = self.forward(
                        ids, pos, depth=1, delta=torch.zeros_like(hidden).float()
                    )
                    self.parity.update(
                        hook_error=hook_error,
                        zero_edit_error=float((h0 - hidden).abs().max()),
                    )
                err = (self.decoder.norm(streams[:, -1]) - hidden).abs().max().item()
                last = (layer_values[:, -1, 0] - gap).abs().max().item()
                self.parity["norm_error"] = max(self.parity.get("norm_error", 0), err)
                self.parity["lens_error"] = max(self.parity.get("lens_error", 0), last)
                if (
                    max(self.parity.values()) > 0.126
                    or self.parity["norm_error"] > 0.001
                ):
                    raise ValueError(f"Hook check failed {self.parity}")

        def combine(parts):
            return torch.cat(parts).numpy()[order] if parts else None

        return combine(results), combine(states), combine(lenses)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()
