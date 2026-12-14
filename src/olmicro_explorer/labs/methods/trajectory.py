"""Instrumented private replay from the verified parent checkpoints."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..common import check_plan, load, manifest, read, save, sha


def steps(n):
    return sorted({0, n, n // 3, 2 * n // 3, *(2**i for i in range(n.bit_length()))})


def run(work, out, size, seed, device):
    import torch

    from ...data import splits as prepared
    from ...models import scoring
    from ...training import matched
    from ...training.compare import Comparison
    from ...training.loops import Reward
    from ...training.stages import reload
    from ..research.replicate import verify

    small = size == "275m"
    name = ("small" if small else "big") + f"-{seed}"
    root = work / name
    cfg = Comparison(seed=seed)
    md = read(root / "manifest.json")
    if md["config"] != asdict(cfg) or verify(root, small) != read(
        root / "verified.json"
    ):
        raise ValueError("Unexpected parent")
    source = work / ("small-split.json.gz" if small else "split.json.gz")
    if sha(source) != md["audit"]["prepared_sha256"]:
        raise ValueError("Different training split")
    splits, _, _ = prepared.load(source, md["model"], md["revision"], cfg)
    torch.manual_seed(seed)
    m = load(root, size, device)
    m.base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    folder = out / name
    inputs = read(root / "verified.json")
    if small:
        inputs["human_head"] = sha(root / "reward_human/head.safetensors")
        inputs["calibration"] = sha(root / "reward_human/scale.json")
    check_plan(
        folder,
        manifest(
            m,
            __file__,
            inputs=inputs,
            split=sha(source),
            config=asdict(cfg),
            training=sha(matched.__file__),
            batching=sha(scoring.__file__),
        ),
    )
    reload(m, root / "sft", None)
    start = m.snapshot()
    preview = splits["eval"][0].prompt

    def probe():
        with torch.no_grad():
            return m.base.get_output_embeddings()(m.features(preview)[-1]).float()

    def stage(arm, n, fit, head=None):
        dest = folder / arm
        done = dest / "complete.json"
        if done.exists():
            result = read(done)
            if result["metrics"] != sha(dest / "metrics.jsonl") or any(
                sha(dest / k / "adapter_model.safetensors") != v
                for k, v in result["digests"].items()
            ):
                raise RuntimeError("Changed saved data")
            return
        m.restore(start)
        dest.mkdir(parents=True, exist_ok=True)
        pending = {}
        hashes = {}

        def snapshot(i):
            if i not in steps(n):
                return
            path = dest / str(i)
            cpu = torch.random.get_rng_state()
            gpu = torch.cuda.get_rng_state() if m.device.type == "cuda" else None
            m.save(path, head)
            hashes[str(i)] = sha(path / "adapter_model.safetensors")
            if not torch.equal(cpu, torch.random.get_rng_state()) or (
                gpu is not None and not torch.equal(gpu, torch.cuda.get_rng_state())
            ):
                raise RuntimeError("Saving changed the training RNG")
            print(name, arm, i, n, flush=True)

        count = 0
        snapshot(0)
        log = dest / "metrics.jsonl"
        with log.open("w") as stream:

            def emit(**kw):
                nonlocal count
                count += 1
                print(
                    json.dumps(
                        {"step": count, **kw, **pending},
                        allow_nan=False,
                        separators=(",", ":"),
                    ),
                    file=stream,
                    flush=True,
                )
                pending.clear()
                snapshot(count)

            fit(emit, pending.update)
        if count != n:
            raise RuntimeError("Wrong step count")
        final = m.snapshot()
        logits = probe()
        m.restore(start)
        reload(m, dest / str(n), head)
        error = float((logits - probe()).abs().max())
        if error or any(
            not torch.equal(a, b) for a, b in zip(final, m.params, strict=True)
        ):
            raise RuntimeError("Reload failed")
        delta = None
        if (root / arm / "adapter_model.safetensors").exists():
            reload(m, root / arm, None)
            delta = max(
                float((a - b.detach()).abs().max())
                for a, b in zip(final, m.params, strict=True)
            )
        save(
            done,
            {
                "steps": count,
                "digests": hashes,
                "metrics": sha(log),
                "reload": error,
                "endpoint": delta,
            },
        )
        print(name, arm, "endpoint error", delta, flush=True)

    arms = ["ai", "human"] if small else ["ai"]
    ref = matched.reference_scores(m, splits["dpo"], cfg)
    for label in arms:
        stage(
            "dpo_" + label,
            288,
            lambda log, capture, label=label: matched.preference(
                m, splits["dpo"], cfg, log, label=label, reference=ref, capture=capture
            ),
        )
    if small:
        for label in arms:
            head = m.head()
            if label == "human":
                reload(m, root / "reward_human", head)
                reward = Reward(
                    m.snapshot(),
                    head.requires_grad_(False),
                    **read(root / "reward_human/scale.json"),
                )
            else:
                stage(
                    "reward_ai",
                    256,
                    lambda log, capture, head=head: matched.preference(
                        m, splits["rm"], cfg, log, label="ai", head=head
                    ),
                    head,
                )
                reload(m, folder / "reward_ai" / "256", head)
                reward = matched.calibrate(m, splits["rm"], cfg, head)
            for method in ("grpo", "ppo"):
                critic = m.head() if method == "ppo" else None
                stage(
                    method + "_" + label,
                    48,
                    lambda log, capture, reward=reward, critic=critic: matched.online(
                        m,
                        splits["rl"],
                        cfg,
                        log,
                        reference=start,
                        reward=reward,
                        critic=critic,
                        capture=capture,
                    ),
                    critic,
                )
    m.restore(start)
    save(
        folder / "complete.json",
        {p.parent.name: read(p) for p in sorted(folder.glob("*/complete.json"))},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--size", choices=["275m", "3b"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run(a.work, a.out, a.size, a.seed, a.device)


if __name__ == "__main__":
    main()
