"""Vary distinct HH prompts at fixed update counts and cross reuse with KL strength."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from ..common import check_plan, load, manifest, read, save, sha

SPLIT = "a728e82aecaae254cfe1f2fb4e91ac9eab4f6acac85435891aeacbd31c2a77fc"


def schedule(items, repeat, seed):
    from ...models.scoring import batches

    return [
        batch
        for i in range(4)
        for batch in batches(
            items[:96] if repeat else items[96 * i : 96 * (i + 1)],
            4,
            lambda x: len(x.prompt),
            seed + i,
        )
    ]


def replay(m, start, path, fit, n, marks, expected):
    import torch

    from ...training.stages import reload

    path.mkdir(exist_ok=True)
    done = path / "complete.json"
    if done.exists():
        result = read(done)
        if result["metrics"] != sha(path / "metrics.jsonl") or any(
            sha(path / k / "adapter_model.safetensors") != v
            for k, v in result["digests"].items()
        ):
            raise ValueError("Modified stage")
        return
    m.restore(start)
    pending = {}
    hashes = {}
    count = 0

    def snapshot(k):
        if k not in marks:
            return
        with torch.random.fork_rng():
            m.save(path / str(k))
        hashes[str(k)] = sha(path / str(k) / "adapter_model.safetensors")
        print(path.parent.name, path.name, k, flush=True)

    snapshot(0)
    with (path / "metrics.jsonl").open("w") as f:

        def emit(**values):
            nonlocal count
            count += 1
            print(
                json.dumps({"step": count, **values, **pending}, allow_nan=False),
                file=f,
                flush=True,
            )
            pending.clear()
            snapshot(count)

        fit(emit, pending.update)
    if count != n:
        raise ValueError("Missing updates")
    final = m.snapshot()
    m.restore(start)
    reload(m, path / str(n), None)
    if not all(torch.equal(x, y) for x, y in zip(final, m.params, strict=True)):
        raise ValueError("Reload mismatch")
    delta = None
    if expected:
        reload(m, expected, None)
        expected_weights = m.snapshot()
        reload(m, path / "48", None)
        delta = max(
            float((x - y).abs().max())
            for x, y in zip(expected_weights, m.params, strict=True)
        )
        m.restore(start)
    save(
        done,
        {
            "steps": n,
            "digests": hashes,
            "metrics": sha(path / "metrics.jsonl"),
            "reload": 0,
            "endpoint": None,
            "check48": delta,
        },
    )


def run(a, seed):
    import torch

    from ...data import splits
    from ...models import scoring
    from ...training import matched
    from ...training.compare import Comparison
    from ...training.loops import Reward
    from ...training.stages import reload
    from ..research.replicate import prepare_small, verify

    root = a.parents / f"small-{seed}"
    md = read(root / "manifest.json")
    if sha(a.large) != SPLIT or verify(root, True) != read(root / "verified.json"):
        raise ValueError("Unexpected input")
    a.dest.mkdir(exist_ok=True, parents=True)
    copy = a.dest / "expanded.json.gz"
    prepare_small(a.large, copy)
    cfg = Comparison(seed=seed, dpo=2304, dpo_epochs=1, rl=384)
    split, _, _ = splits.load(copy, md["model"], md["revision"], cfg)
    old, _, _ = splits.load(
        a.parents / "small-split.json.gz",
        md["model"],
        md["revision"],
        Comparison(seed=seed),
    )
    if any(v != split[k][: len(v)] for k, v in old.items()):
        raise ValueError("Different split prefix")
    ids = [ex.pid for group in split.values() for ex in group]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate prompt")
    torch.manual_seed(seed)
    m = load(root, "275m", a.device)
    m.base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    dest = a.dest / root.name
    check_plan(
        dest,
        manifest(
            m,
            __file__,
            split=sha(copy),
            source=read(root / "verified.json"),
            cfg=asdict(cfg),
            training=sha(matched.__file__),
            batch=sha(scoring.__file__),
            head=sha(root / "reward_human/head.safetensors"),
            scale=sha(root / "reward_human/scale.json"),
        ),
    )
    reload(m, root / "sft", None)
    start = m.snapshot()
    if a.stage in ("dpo", "both"):
        ref = matched.reference_scores(m, split["dpo"], cfg)
        for label in ["ai", "human"]:

            def fit(log, capture, label=label):
                matched.preference(
                    m,
                    split["dpo"],
                    cfg,
                    log,
                    label=label,
                    reference=ref,
                    capture=capture,
                )

            replay(
                m,
                start,
                dest / ("distinct_" + label),
                fit,
                288,
                [0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 288],
                None,
            )
    if a.stage in ("rl", "both"):
        head = m.head()
        reload(m, root / "reward_human", head)
        reward = Reward(
            m.snapshot(),
            head.requires_grad_(False),
            **read(root / "reward_human/scale.json"),
        )
        for kl in (0.20, 0.05):
            for repeated in [True, False]:
                seq = schedule(split["rl"], repeated, seed)
                key = ("reuse" if repeated else "fresh") + f"_{int(kl * 100):02}"

                def fit(log, capture, seq=seq, kl=kl):
                    matched.online(
                        m,
                        split["rl"],
                        replace(cfg, kl=kl),
                        log,
                        reference=start,
                        reward=reward,
                        critic=None,
                        schedule=seq,
                        capture=capture,
                    )

                replay(
                    m,
                    start,
                    dest / key,
                    fit,
                    192,
                    [0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 144, 160, 176, 192],
                    root / "grpo_human" if kl == 0.20 else None,
                )
    save(
        dest / "complete.json",
        {p.parent.name: read(p) for p in sorted(dest.glob("*/complete.json"))},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["parents", "large", "dest"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[2718, 3141])
    p.add_argument("--stage", choices=["dpo", "rl", "both"], default="both")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    for seed in a.seeds:
        run(a, seed)


if __name__ == "__main__":
    main()
