"""Matched-budget LoRA trajectories for the evidence task."""

import json
import os
import random
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from ...models.lora import Update
from ...models.policies import Policies
from ...models.scoring import select
from ...runtime.store import copy, sha, write
from ...training.stages import reload
from ..evidence import evidence_world as ew
from ..evidence import world
from ..restoration.trial import token_ids

HERE = Path(__file__).parent
SEEDS = (17, 29, 43)
ARMS = ("sorted", "fixed", "multi", "repair")
STEPS = (26, 64, 128, 256)
BATCH = 32
RATE = 5e-4


def persist(root, path):
    backup = os.environ.get("OLMICRO_CAMPAIGN")
    if backup:
        copy(path, Path(backup) / root.name / path.relative_to(root), sha(path))


def action(o):
    return world.KEYS[world.menu(o).index(ew.belief_oracle(o)[0])]


def material():
    clean, repair = [], []
    rng = random.Random(41291)
    for i in range(1600):
        c = ew.make_case("train", i, 1337)
        cost = world.COSTS[i % 2]
        steps = ew.oracle_episode(c, cost, 3)["steps"]
        for s in steps:
            obs = s["observation"]
            clean.append((i, obs, world.KEYS[world.menu(obs).index(s["action"])]))
            env = ew.EvidenceWorld(c, cost, 3)
            for _ in range(rng.randint(1, 3)):
                env.step(rng.choice(world.menu(env.observation())[6:]))
            o = env.observation()
            repair.append((i, o, action(o)))
    if len(clean) != 2048:
        raise ValueError("Unexpected demonstration count")
    return clean, repair


def display(obs, arm, seed, i, epoch):
    if arm == "sorted":
        return world.prompt(obs)
    if arm == "fixed":
        return world.prompt(obs, True)
    from itertools import permutations

    orders = list(permutations(range(4)))
    ix = random.Random(10000 * seed + i).sample(orders, 4)[epoch]
    return world.prompt(dict(obs, records=[obs["records"][j] for j in ix]), True)


def examples(data, arm, seed, epoch):
    rows = data[int(arm == "repair" and epoch == 3)]
    pairs = [(display(o, arm, seed, i, epoch), a) for i, o, a in rows]
    random.Random(seed + epoch * 1000).shuffle(pairs)
    return pairs


def learn(model, seq, targets, update):
    h = select(model, seq, [[len(s) - 1] for s in seq])
    z = model.base.get_output_embeddings()(h).float()
    z.index_fill_(-1, model.invalid, -torch.inf)
    loss = F.cross_entropy(z, targets)
    loss.backward()
    return [loss.item(), update.step(), (z.argmax(-1) == targets).float().mean().item()]


def train(bank, root, data, arm, seed):
    import hashlib

    name = f"{arm}-{seed}"
    folder = root / name
    folder.mkdir(exist_ok=True, parents=True)
    meta = dict(
        arm=arm,
        seed=seed,
        rate=RATE,
        batch=BATCH,
        revision=bank.manifest["revision"],
        base=sha(bank.root / "sft/adapter_model.safetensors"),
        code=sha(HERE / "train.py"),
        generator=sha(Path(ew.__file__)),
        display=sha(Path(world.__file__)),
    )
    log = folder / "training.json"
    state = dict(meta=meta, history=[], weights={}, epochs=[])
    if log.exists():
        state = json.loads(log.read_text())
        if state["meta"] != meta:
            raise ValueError("Training configuration changed")
        for step, digest in state["weights"].items():
            if sha(folder / step / "adapter_model.safetensors") != digest:
                raise ValueError("Wrong snapshot")
        if len(state["history"]) == STEPS[-1]:
            print("Already finished", name, flush=True)
            return
    model = bank.model
    torch.manual_seed(seed)
    reload(model, bank.root / "sft", None)
    update = Update(model, RATE)
    done = len(state["history"])
    if done:
        reload(model, folder / str(done), None)
        snapshot = folder / f"state-{done}.pt"
        if sha(snapshot) != state["optimizer"]:
            raise ValueError("Wrong optimizer")
        checkpoint = torch.load(snapshot, map_location="cpu", weights_only=True)
        update.opt.load_state_dict(checkpoint["opt"])
        torch.set_rng_state(checkpoint["cpu"])
        if "cuda" in checkpoint:
            torch.cuda.set_rng_state(checkpoint["cuda"])
    start = monotonic()
    codes = {c: token_ids(model, " " + c) for c in world.KEYS}
    if any(len(v) != 1 for v in codes.values()):
        raise ValueError("Actions must be atomic")
    for epoch in range(4):
        pairs = examples(data, arm, seed, epoch)
        fingerprint = hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
        if len(state["epochs"]) <= epoch:
            state["epochs"].append(fingerprint)
        if state["epochs"][epoch] != fingerprint:
            raise ValueError("Wrong replay order")
        seq = model.tok([p for p, a in pairs], add_special_tokens=False)["input_ids"]
        y = torch.tensor([codes[a][0] for p, a in pairs], device=model.device)
        if max(map(len, seq)) >= model.base.config.max_position_embeddings:
            raise ValueError("Long sequence")
        if (
            token_ids(model, pairs[0][0] + " " + pairs[0][1])
            != seq[0] + codes[pairs[0][1]]
        ):
            raise ValueError("Merged target")
        for k in range(0, len(seq), BATCH):
            step = (epoch * len(seq) + k) // BATCH + 1
            if step <= done:
                continue
            stats = learn(model, seq[k : k + BATCH], y[k : k + BATCH], update)
            state["history"].append(stats)
            if step in STEPS:
                dst = folder / str(step)
                model.save(dst)
                for filename in ("adapter_model.safetensors", "adapter_config.json"):
                    persist(root, dst / filename)
                state["weights"][str(step)] = sha(dst / "adapter_model.safetensors")
                snapshot = folder / f"state-{step}.pt"
                payload = {"opt": update.opt.state_dict(), "cpu": torch.get_rng_state()}
                if model.device.type == "cuda":
                    payload["cuda"] = torch.cuda.get_rng_state()
                torch.save(payload, snapshot)
                state["optimizer"] = sha(snapshot)
                persist(root, snapshot)
                write(log, state)
                persist(root, log)
                if done:
                    prior = folder / f"state-{done}.pt"
                    prior.unlink(missing_ok=True)
                    if os.environ.get("OLMICRO_CAMPAIGN"):
                        (
                            Path(os.environ["OLMICRO_CAMPAIGN"])
                            / root.name
                            / name
                            / prior.name
                        ).unlink(missing_ok=True)
                done = step
                print(
                    name,
                    step,
                    round(monotonic() - start, 1),
                    [round(x, 3) for x in stats],
                    flush=True,
                )
    if len(state["history"]) != 256:
        raise ValueError("Incomplete")


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    bank = Policies("275m", args.device)
    root = bank.root / "campaign" / "trajectories"
    data = material()
    for seed in args.seeds:
        for arm in args.arms:
            train(bank, root, data, arm, seed)
    print("Training complete", flush=True)


if __name__ == "__main__":
    main()
