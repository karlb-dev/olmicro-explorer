"""Batched completion scoring and sampling for paired experiments."""

import random

import torch
import torch.nn.functional as F


def batches(items, size, length, seed=None):
    # Bucket by total length. Keep examples together across arms and epochs so
    # even reference scores use the same precision and padded shapes.
    items = sorted(items, key=length)
    groups = [items[i : i + size] for i in range(0, len(items), size)]
    if seed is not None:
        random.Random(seed).shuffle(groups)
    return groups


def hidden(model, sequences):
    # Right padding is never attended to by a real token in a causal pass.
    # Only gather states before the padding. Generation uses masked left pads.
    width = max(map(len, sequences))
    width = ((width + 15) // 16) * 16
    pad = model.tok.pad_token_id
    ids = torch.tensor(
        [s + [pad] * (width - len(s)) for s in sequences], device=model.device
    )
    decoder = model.base.get_decoder()
    if torch.is_grad_enabled() and getattr(decoder, "gradient_checkpointing", False):
        # Transformers only checkpoints in train mode. Both attention and LoRA
        # have zero dropout here. Restore eval mode before any cached sampling.
        decoder.train()
        try:
            return decoder(input_ids=ids, use_cache=False).last_hidden_state
        finally:
            decoder.eval()
    return decoder(input_ids=ids, use_cache=False).last_hidden_state


def select(model, sequences, positions):
    states = hidden(model, sequences)
    stride = states.shape[1]
    indices = torch.tensor(
        [i * stride + j for i, pos in enumerate(positions) for j in pos],
        device=model.device,
    )
    return states.flatten(0, 1).index_select(0, indices)


def scores(model, pairs, critic=None, *, capture=None):
    """Flatten only action positions. Return one log probability and value per action."""
    seq = [p + a[:-1] for p, a in pairs]
    positions = [range(len(p) - 1, len(p) + len(a) - 1) for p, a in pairs]
    states = select(model, seq, positions)
    logits = model.base.get_output_embeddings()(states).float()
    logits.index_fill_(-1, model.invalid, -torch.inf)
    targets = torch.tensor([j for _, a in pairs for j in a], device=model.device)
    logp = -F.cross_entropy(logits, targets, reduction="none")
    values = critic(states.float()).squeeze(-1) if critic is not None else None
    if capture is not None:
        with torch.no_grad():
            # Chunk the temporary full-vocabulary distribution on the GPU.
            chunks = []
            for z in logits.detach().split(64):
                log_probs = z.log_softmax(-1)
                chunks.append(-(log_probs.exp() * log_probs.nan_to_num()).sum(-1))
            capture(entropy=torch.cat(chunks).tolist())
    return logp, values


def rewards(model, pairs, head):
    seq = [p + (a[:-1] if a[-1] == model.eos else a) for p, a in pairs]
    return head(select(model, seq, [[len(s) - 1] for s in seq]).float()).squeeze(-1)


def sequence_logps(model, pairs):
    lp, _ = scores(model, pairs)
    return torch.stack([x.sum() for x in lp.split([len(a) for _, a in pairs])])


def comparisons(examples):
    return [(x.prompt, a) for x in examples for a in (x.win, x.lose)]


@torch.no_grad()
def sample(model, prompts, n, tokens, temperature=1.0, top_p=1.0):
    width = max(map(len, prompts))
    pad = model.tok.pad_token_id
    ids = torch.tensor(
        [[pad] * (width - len(p)) + p for p in prompts], device=model.device
    )
    mask = torch.tensor(
        [[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=model.device
    )
    seq = model.base.generate(
        input_ids=ids,
        attention_mask=mask,
        num_return_sequences=n,
        max_new_tokens=tokens,
        use_cache=True,
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=top_p,
        suppress_tokens=model.suppress,
        eos_token_id=model.eos,
        pad_token_id=pad,
    )
    return [
        r[: r.index(model.eos) + 1] if model.eos in r else r
        for r in seq[:, width:].tolist()
    ]
