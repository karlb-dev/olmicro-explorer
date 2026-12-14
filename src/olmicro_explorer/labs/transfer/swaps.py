"""Bidirectional Q/V transplants with fixed shapes and cached prefix states."""

import re
from contextlib import ExitStack
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from ...models.policies import Policies
from ..policy_tests.answerability import render
from ..suggestion.focus_report import digest, read
from .jobs import Job
from .passages import SHA, choices, encode, groups, load_questions

POLICIES = ("sft", "dpo_ai")
STARTS = range(0, 30, 5)
KEY = re.compile(
    r"\.layers\.(\d+)\.(?:linear_attn|self_attn)\.([qv])_proj\.lora_([AB])\.weight$"
)


def mix(recipient, donor, blocks, projections):
    if recipient.keys() != donor.keys():
        raise ValueError("Adapters have different parameter sets")
    out = {}
    selected = set()
    for key, base in recipient.items():
        m = KEY.search(key)
        if m is None or base.shape != donor[key].shape:
            raise ValueError("Unexpected factor " + key)
        layer, projection, factor = m.groups()
        change = int(layer) in blocks and projection in projections
        if change:
            selected.add((int(layer), projection, factor))
        out[key] = donor[key] if change else base
    if len(selected) != 2 * len(blocks) * len(projections):
        raise ValueError("Unpaired factors")
    return out


def apply(model, state):
    status = set_peft_model_state_dict(model.peft, state)
    if status.unexpected_keys or any("lora_" in k for k in status.missing_keys):
        raise ValueError("Invalid hybrid")


class Readout:
    """Cache only recipient activations preceding the first modified block."""

    def __init__(self, model, seqs, letters):
        self.model = model
        self.decoder = model.base.get_decoder()
        self.pieces = []
        self.options = torch.tensor(
            [model.tok.encode(" " + k, add_special_tokens=False)[0] for k in letters],
            device=model.device,
        )
        with ExitStack() as stack:
            for j, layer in enumerate(self.decoder.layers):

                def remember(_, args, kwargs, index=j):
                    if index == 0:
                        self.pieces.append(({}, []))
                    inputs, kw = self.pieces[-1]
                    if index in STARTS:
                        inputs[index] = args[0]
                    kw.append(kwargs)

                stack.enter_context(
                    layer.register_forward_pre_hook(remember, with_kwargs=True)
                )
            self.reference = choices(model, seqs, letters)
        self.batches = []
        for (indices, group), (inputs, kw) in zip(
            groups(seqs, 32), self.pieces, strict=True
        ):
            pos = torch.tensor([len(s) - 1 for s in group], device=model.device)
            self.batches.append((indices, pos, inputs, kw))
        self.error = max(
            float(
                (self.run(j, one=True) - self.reference[self.batches[0][0]]).abs().max()
            )
            for j in STARTS
        )
        if self.error > 1e-5:
            raise ValueError(f"Prefix check failed {self.error}")

    def run(self, start, one=False):
        out = torch.empty(self.reference.shape, device=self.model.device)
        for ix, pos, inputs, kw in self.batches:
            h = inputs[start]
            for j in range(start, len(self.decoder.layers)):
                h = self.decoder.layers[j](h, **kw[j])
            z = self.decoder.norm(h)[torch.arange(len(ix), device=h.device), pos]
            logits = self.model.base.get_output_embeddings()(z).float()
            logits.index_fill_(-1, self.model.invalid, -torch.inf)
            v = logits[:, self.options]
            mass = (v.logsumexp(-1) - logits.logsumexp(-1)).exp()
            greedy = torch.where(
                logits.argmax(-1)[:, None] == self.options,
                torch.arange(len(self.options), device=h.device),
                -1,
            ).amax(1)
            vals = torch.cat((v.softmax(-1), mass[:, None], greedy[:, None]), 1)
            if one:
                return vals.cpu()
            out[ix] = vals
        return out.cpu()


def payload(values):
    return {k: v.numpy().astype("d").round(7).tolist() for k, v in values.items()}


@torch.inference_mode()
def main():
    bank = Policies("3b", "cuda")
    model = bank.model
    path = bank.root / "reading/answerability.json"
    items = read(path)["items"]
    lab = [
        model.tok.encode(render(r, i), add_special_tokens=False)
        for r in items
        for i in range(4)
    ]
    passages = encode(model, load_questions(bank.root), [0, 1])
    job = Job(
        bank,
        "swaps",
        __file__,
        POLICIES,
        {
            "lab": digest(path),
            "sha": SHA,
            "scorer": digest(Path(__file__).with_name("passages.py")),
            "starts": list(STARTS),
            "size": 5,
        },
    )
    states = {
        k: load_file(bank.root / k / "adapter_model.safetensors") for k in POLICIES
    }
    if any(len(state) != 120 for state in states.values()):
        raise ValueError("Expected 30 Q and V adapter pairs")
    controls = {}
    for name in POLICIES:
        apply(model, states[name])
        controls[name] = {
            "lab": choices(model, lab, "ABCD"),
            "passage": choices(model, passages),
        }
        key = name + "/base"
        if key not in job.records:
            job.save(key, payload(controls[name]))
        elif job.records[key] != payload(controls[name]):
            raise ValueError("Different cached reference")
    for recipient, donor in (POLICIES, POLICIES[::-1]):
        a, b = states[recipient], states[donor]
        for tag, blocks, ref in (("noop", [], recipient), ("all", range(30), donor)):
            apply(model, mix(a, b, blocks, "qv"))
            if any(
                not torch.equal(obs, controls[ref][k])
                for k, obs in [
                    ("lab", choices(model, lab, "ABCD")),
                    ("passage", choices(model, passages)),
                ]
            ):
                raise ValueError("Failed control " + tag)
            print(recipient, tag, "matched", flush=True)
        apply(model, a)
        readers = {
            "lab": Readout(model, lab, "ABCD"),
            "passage": Readout(model, passages, "AB"),
        }
        for start in STARTS:
            for proj in ("qv", "q", "v"):
                key = f"{recipient}/{start + 1}/{proj}"
                if key in job.records:
                    continue
                apply(model, mix(a, b, range(start, start + 5), proj))
                result = payload({k: v.run(start) for k, v in readers.items()})
                result["prefix_error"] = max(v.error for v in readers.values())
                job.save(key, result)
        del readers
    job.finish(38)


if __name__ == "__main__":
    main()
