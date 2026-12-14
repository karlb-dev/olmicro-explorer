"""The intervention design and durable condition-level checkpoints."""

import os
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file

from ...runtime.store import copy
from ..suggestion.focus_report import digest
from ..transfer.jobs import dump, load
from ..transfer.swaps import apply, mix
from . import adapter_surgery as surgery

A = list(range(6, 11))
B = list(range(11, 16))
ARMS = {
    "sft": ("sft", [], 0),
    "dpo_ai": ("dpo_ai", [], 0),
    "restore": ("dpo_ai", B, 1),
    "half": ("dpo_ai", B, 0.5),
    "quarter": ("dpo_ai", B, 0.25),
    "threequarters": ("dpo_ai", B, 0.75),
    "early": ("dpo_ai", A, 1),
    "joint": ("dpo_ai", A + B, 1),
    "control": ("dpo_ai", [2, 4, 18, 24, 30], 1),
    "reverse": ("sft", B, 1),
}
FREE = ("sft", "dpo_ai", "restore", "joint")
HERE = Path(__file__).parent


def token_ids(model, text):
    return model.tok.encode(text, add_special_tokens=False)


def generate(model, prompts, limit=32, batch=24):
    from ..transfer.passages import groups

    answers = [None] * len(prompts)
    pad = model.tok.pad_token_id
    for ix, group in groups(prompts, batch):
        n = max(map(len, group))
        ids = torch.tensor(
            [[pad] * (n - len(t)) + t for t in group], device=model.device
        )
        if n + limit > model.base.config.max_position_embeddings:
            raise ValueError("Would truncate")
        out = model.base.generate(
            input_ids=ids,
            attention_mask=ids.ne(pad).long(),
            do_sample=False,
            use_cache=True,
            max_new_tokens=limit,
            suppress_tokens=model.suppress,
            pad_token_id=pad,
            eos_token_id=model.eos,
        )
        for i, t in zip(ix, out[:, n:].tolist(), strict=True):
            answers[i] = {
                "text": model.tok.decode(t, skip_special_tokens=True),
                "eos": model.eos in t,
            }
    return answers


class Study:
    def __init__(self, bank, name, source, policies, inputs):
        self.bank = bank
        self.start = monotonic()
        self.path = bank.root / "followup" / (name + ".json.gz")
        self.path.parent.mkdir(exist_ok=True)
        folder = os.getenv("OLMICRO_FOLLOWUP")
        self.backup = (Path(folder) / self.path.name) if folder else None
        meta = {
            "code": digest(Path(source)),
            "trial": digest(Path(__file__)),
            "hook": digest(Path(surgery.__file__)),
            "revision": bank.manifest["revision"],
            "weights": {
                p: digest(bank.root / p / "adapter_model.safetensors") for p in policies
            },
            **inputs,
        }
        self.data = {"meta": meta, "records": {}}
        old = self.path if self.path.exists() else self.backup
        if old and old.is_file():
            self.data = load(old)
            if self.data["meta"] != meta:
                raise ValueError(f"Cannot mix results at {old}")
            dump(self.path, self.data)
        self.records = self.data["records"]

    def save(self, key, result):
        self.records[key] = result
        dump(self.path, self.data)
        if self.backup:
            copy(self.path, self.backup, digest(self.path))
        print(f"{monotonic() - self.start:.1f}s {len(self.records)} {key}", flush=True)

    def finish(self, keys):
        if set(self.records) != set(keys):
            raise ValueError("Incomplete")
        if self.backup:
            copy(self.path, self.backup, digest(self.path))
        print("Complete", self.path, digest(self.path), flush=True)


@torch.inference_mode()
def run(job, probe, measure, names=tuple(ARMS)):
    bank = job.bank
    raw = {
        p: load_file(bank.root / p / "adapter_model.safetensors")
        for p in ("sft", "dpo_ai")
    }
    snapshots = {p: surgery.capture(bank.use(p).peft, label=p) for p in raw}
    direct = {p: probe(bank.use(p)) for p in raw}
    checks = {}

    def check(tag, x, y):
        diff = (x - y).abs().max().item()
        if not diff <= 1e-5:
            raise ValueError(f"Parity {tag} {diff}")
        checks[tag] = diff

    for target, donor in (("dpo_ai", "sft"), ("sft", "dpo_ai")):
        model = bank.use(target)
        for tag, source, alpha, ref in (
            ("noop", donor, 0, target),
            ("same", target, 1, target),
            ("whole", donor, 1, donor),
        ):
            with surgery.interpolate(model.peft, snapshots[source], alpha=alpha):
                check(target + "/" + tag, probe(model), direct[ref])
        try:
            apply(model, mix(raw[target], raw[donor], range(10, 15), "qv"))
            expected = probe(model)
        finally:
            apply(model, raw[target])
        with surgery.interpolate(model.peft, snapshots[donor], blocks=B, alpha=1):
            check(target + "/selected", probe(model), expected)
        check(target + "/after", probe(model), direct[target])
    if "checks" not in job.records:
        job.save("checks", checks)
    for name in names:
        target, blocks, amount = ARMS[name]
        if name in job.records:
            continue
        model = bank.use(target)
        if blocks:
            donor = "sft" if target == "dpo_ai" else "dpo_ai"
            with surgery.interpolate(
                model.peft, snapshots[donor], blocks=blocks, alpha=amount
            ) as info:
                result = measure(model, name)
                result["intervention"] = info
            check(name + "/restored", probe(model), direct[target])
            result["restore_error"] = checks[name + "/restored"]
        else:
            result = measure(model, name)
        job.save(name, result)
    job.finish(["checks", *names])
