"""Transfer a paired AI-minus-human update across training methods for evaluation."""

import argparse
import random
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from safetensors.torch import load_file

from ...files import read_gz, write_gz
from ...models.policies import POLICIES, Policies
from ...runtime.store import read, sha
from ..policy_tests import answerability, reading
from .geometry import KEY, analyze

PAIRS = {"ppo": "grpo", "grpo": "ppo"}
EDITS = ("human", "ai", "plus", "minus", "scramble", "dpo")


def install(a, b, pos, neg, scale):
    # Preserve the native matrix multiplication shape. A concatenated rank-24
    # matmul can change bf16 rounding even when its extra columns are zero.
    pending = []

    def before(_, args):
        pending.append(args[0])

    def after(_, args, out):
        x = pending.pop()

        def delta(pair):
            return torch.nn.functional.linear(
                torch.nn.functional.linear(x, pair[0]), pair[1]
            ).float()

        return (out.float() - scale * delta(neg) + scale * delta(pos)).to(out.dtype)

    return [a.register_forward_pre_hook(before), b.register_forward_hook(after)]


@contextmanager
def inject(model, positive, negative, scale, randomize=False):
    if torch.is_grad_enabled():
        raise ValueError("Inference only")
    old = []
    blocks = len(model.base.get_decoder().layers)
    signs = [1, -1] * (blocks // 2)
    random.Random(73269).shuffle(signs)
    try:
        for path, mod in model.peft.named_modules():
            key = path + ".lora_A.weight"
            match = KEY.search(key)
            if not match or not hasattr(mod, "lora_A"):
                continue
            a = mod.lora_A["default"]
            b = mod.lora_B["default"]
            if mod.scaling["default"] != 2 or mod.merged:
                raise ValueError("Wrong scale")

            def factors(w, key=key, a=a, b=b):
                return w[key].to(a.weight), w[key.replace("lora_A", "lora_B")].to(
                    b.weight
                )

            s = scale * signs[int(match.group(1))] if randomize else scale
            old.extend(install(a, b, factors(positive), factors(negative), s))
        if len(old) != 4 * blocks:
            raise ValueError("Missing Q/V updates")
        yield
    finally:
        for handle in reversed(old):
            handle.remove()


@torch.no_grad()
def run(size, device, batch):
    bank = Policies(size, device)
    root = bank.root
    g = analyze(root)
    norms = dict(
        zip(("dpo", "ppo", "grpo"), g["matrix"]["all"]["difference"], strict=True)
    )
    lab = read(root / "reading/answerability.json")["items"]
    holdout = read(root / "reading/holdout.json")["items"]
    path = root / "campaign/arithmetic.json.gz"
    cfg = dict(
        size=size,
        code=sha(Path(__file__)),
        device=device,
        batch=batch,
        weights=g["inputs"],
        sources=[
            sha(root / "reading" / (n + ".json")) for n in ("answerability", "holdout")
        ],
        norms=norms,
    )
    data = read_gz(path) if path.exists() else dict(meta=cfg, results={}, checks={})
    if data["meta"] != cfg:
        raise ValueError("Arithmetic metadata changed")
    raw = {k: load_file(root / k / "adapter_model.safetensors") for k in POLICIES}
    start = monotonic()
    for target, peer in PAIRS.items():

        def probe(m):
            return np.asarray(reading.measure(m, holdout[:2], batch))

        def measure(m):
            x = np.asarray(reading.measure(m, holdout, batch)).mean(2)
            y = answerability.measure(m, lab, batch)
            return {
                "cards": x.tolist(),
                "lab": [
                    [
                        np.mean([r["p"][q["unknown"]] for r in item]),
                        np.mean([r["mass"] for r in item]),
                    ]
                    for item, q in zip(y, lab, strict=True)
                ],
            }

        m = bank.use(target + "_human")
        h = probe(m)
        a = probe(bank.use(target + "_ai"))
        m = bank.use(target + "_human")
        checks = []
        for s, expected in ((0.0, h), (1.0, a)):
            with inject(m, raw[target + "_ai"], raw[target + "_human"], s):
                actual = probe(m)
                checks.append(float(np.abs(actual - expected).max()))
        if max(checks) > 1e-4 or not np.array_equal(probe(m), h):
            raise ValueError(("Parity", checks))
        data["checks"][target] = checks
        for variant in EDITS:
            k = target + "-" + variant
            if k in data["results"]:
                continue
            if variant in ("ai", "human"):
                out = measure(bank.use(target + "_" + variant))
            else:
                src = "dpo" if variant == "dpo" else peer
                s = norms[target] / norms[src] * (-1 if variant == "minus" else 1)
                m = bank.use(target + "_human")
                with inject(
                    m, raw[src + "_ai"], raw[src + "_human"], s, variant == "scramble"
                ):
                    out = measure(m)
                if not np.array_equal(h, probe(m)):
                    raise ValueError("Failed restore")
            data["results"][k] = out
            write_gz(path, data)
            print(size, k, round(monotonic() - start, 1), flush=True)
    print("Complete", size, sha(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps")
    p.add_argument("--size", nargs="+", choices=["275m", "3b"], default=["275m", "3b"])
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    for size in args.size:
        run(size, args.device, args.batch)
