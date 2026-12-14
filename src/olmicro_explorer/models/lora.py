"""One shared frozen Olmicro backbone and independent copies of the LoRA weights."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from torch import nn


class Model:
    def __init__(self, base, tokenizer):
        # On MPS, bf16 SDPA used different numerics with gradients on and off.
        # DPO and the rollout ratios require identical scoring at identical weights.
        base.set_attn_implementation("eager")
        self.base = base
        self.tok = tokenizer
        self.device = base.device
        self.eos = tokenizer.eos_token_id
        self.peft = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
            ),
            revision=base.config._commit_hash,
        ).eval()  # Deterministic forward passes. Gradients are enabled separately.
        self.params = [p for p in self.peft.parameters() if p.requires_grad]
        # Olmicro pads its output projection past the tokenizer vocabulary.
        valid = set(tokenizer.get_vocab().values()) - {tokenizer.pad_token_id}
        self.suppress = sorted(set(range(base.config.vocab_size)) - valid)
        self.invalid = torch.tensor(self.suppress, device=self.device, dtype=torch.long)

    def head(self):
        layer = nn.Linear(self.base.config.hidden_size, 1, bias=False)
        nn.init.zeros_(layer.weight)
        return layer.to(self.device)

    def snapshot(self):
        return [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def restore(self, state):
        for p, v in zip(self.params, state, strict=True):
            p.copy_(v)

    @contextmanager
    def frozen(self, state):
        current = self.snapshot()
        try:
            self.restore(state)
            with torch.no_grad():
                yield
        finally:
            self.restore(current)

    def save(self, path, head=None):
        self.peft.save_pretrained(path, save_embedding_layers=False)
        if head is not None:
            save_file({"weight": head.weight.detach().cpu()}, path / "head.safetensors")

    def features(self, ids):
        inputs = torch.tensor([ids], device=self.device)
        return self.base.get_decoder()(
            input_ids=inputs, use_cache=False
        ).last_hidden_state[0]

    def score(self, prompt, answer, critic=None):
        # Hidden state before each action predicts that token, including EOS if present.
        states = self.features(prompt + answer[:-1])[-len(answer) :]
        logits = self.base.get_output_embeddings()(states).float()
        logits = logits.index_fill(-1, self.invalid, -torch.inf)
        logp = -F.cross_entropy(
            logits, torch.tensor(answer, device=self.device), reduction="none"
        )
        values = critic(states.float()).squeeze(-1) if critic is not None else None
        return logp, values

    def reward(self, prompt, answer, head):
        # Score the final content token even on rollouts cut short by a length cap.
        content = answer[:-1] if answer[-1] == self.eos else answer
        hidden = self.features(prompt + content)[-1]
        return head(hidden.float()).squeeze(-1)

    @torch.no_grad()
    def sample(self, prompt, n, tokens):
        ids = torch.tensor([prompt], device=self.device)
        output = self.base.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            num_return_sequences=n,
            max_new_tokens=tokens,
            use_cache=True,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            suppress_tokens=self.suppress,
            eos_token_id=self.eos,
            pad_token_id=self.tok.pad_token_id,
        )
        return [
            r[: r.index(self.eos) + 1] if self.eos in r else r
            for r in output[:, len(prompt) :].tolist()
        ]


class Update:
    def __init__(self, model, lr, head=None):
        self.params = model.params + ([] if head is None else list(head.parameters()))
        self.opt = torch.optim.AdamW(
            self.params, lr=lr, weight_decay=0.0, foreach=False
        )
        self.opt.zero_grad(set_to_none=True)

    def step(self):
        norm = nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return norm.item()
