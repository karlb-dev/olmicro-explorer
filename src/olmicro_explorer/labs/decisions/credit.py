"""One-step oracle-critic experiment. Compare estimators on the same fresh public states."""

import argparse
import random
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from torch import no_grad

from ...files import read_gz, write_gz
from ...models.lora import Update
from ...models.policies import Policies
from ...models.scoring import select
from ...runtime.store import sha
from ...training.stages import reload
from ..evidence import evidence_world as ew
from ..evidence import world
from . import decisions as d
from . import train
from .evaluate import measure

METHODS = ("teacher", "expectation", "rloo", "group")
GROUP = 8
BETA = 0.03
RATE = 1e-4
STEPS = 64


def lesson():
    out = []
    for i in range(STEPS * train.BATCH):
        c = ew.make_case("credit-train", i, 83011)
        env = ew.EvidenceWorld(c, world.COSTS[i % 2], 3)
        if i % 4 == 3:
            rng = random.Random(10013 + i)
            for _ in range(rng.randint(1, 3)):
                env.step(rng.choice(world.menu(env.observation())[6:]))
        obs = env.observation()
        q = d.action_values(obs)
        target = world.menu(obs).index(ew.belief_oracle(obs)[0])
        if abs(q[target] - max(q)) > 1e-9:
            raise ValueError("Wrong return")
        out.append((world.prompt(obs, True), q, target))
    return out


def objective(logits, q, teacher, reference, method):
    """One on-policy update per batch. Scores are conditional on the ten actions."""
    lp = logits.log_softmax(-1)
    p = lp.exp()
    v = (p * q).sum(-1)
    kl = (p * (lp - reference)).sum(-1).mean()
    picks = torch.multinomial(p.detach(), GROUP, replacement=True)
    rewards = q.gather(1, picks)
    centered = rewards - rewards.mean(1, keepdim=True)
    sd = rewards.std(1, keepdim=True, unbiased=False)
    tied = rewards.amax(1) == rewards.amin(1)
    if method == "teacher":
        loss = F.nll_loss(lp, teacher)
    elif method == "expectation":
        loss = -v.mean()
    elif method in ("group", "rloo"):
        a = (
            centered * GROUP / (GROUP - 1)
            if method == "rloo"
            else centered / (sd + 1e-6)
        )
        a = a.masked_fill(tied[:, None], 0)
        loss = -(a.detach() * lp.gather(1, picks)).mean()
    else:
        raise ValueError(method)
    exact = p * (q - v[:, None])
    metrics = torch.stack(
        [
            v.mean(),
            (q.amax(1) - v).mean(),
            kl,
            tied.float().mean(),
            exact.norm(dim=1).mean(),
            (-p * lp).sum(1).mean(),
        ]
    )
    return loss + BETA * kl, metrics.detach()


def run(bank, data, seed):
    model = bank.model
    root = bank.root / "campaign" / "credit"
    root.mkdir(exist_ok=True, parents=True)
    path = bank.root / "campaign" / "trajectories" / f"multi-{seed}" / "128"
    reload(model, path, None)
    order = list(data)
    random.Random(seed).shuffle(order)
    seq = model.tok([x[0] for x in order], add_special_tokens=False)["input_ids"]
    q = torch.tensor([x[1] for x in order], device=model.device)
    y = torch.tensor([x[2] for x in order], device=model.device)
    ids = torch.tensor(
        [model.tok.encode(" " + c, add_special_tokens=False)[0] for c in d.KEYS],
        device=model.device,
    )
    b = train.BATCH

    def forward(xs):
        h = select(model, xs, [[len(s) - 1] for s in xs])
        return model.base.get_output_embeddings()(h).float().index_select(1, ids)

    with no_grad():
        ref = torch.cat(
            [forward(seq[i : i + b]).log_softmax(-1) for i in range(0, len(seq), b)]
        )
    for method in METHODS:
        start = monotonic()
        name = f"{method}-{seed}"
        dest = root / (name + ".json.gz")
        folder = root / name
        meta = dict(
            seed=seed,
            method=method,
            code=sha(Path(__file__)),
            task=sha(Path(d.__file__)),
            critic="optimal continuation",
            group=GROUP,
            beta=BETA,
            lr=RATE,
            start=sha(path / "adapter_model.safetensors"),
        )
        if dest.exists():
            obj = read_gz(dest)
            if (
                obj["meta"] != meta
                or sha(folder / "adapter_model.safetensors") != obj["weight"]
            ):
                raise ValueError("Wrong credit study")
            continue
        reload(model, path, None)
        torch.manual_seed(seed + 4073)
        opt = Update(model, RATE)
        history = []
        for i in range(0, len(seq), b):
            logits = forward(seq[i : i + b])
            loss, metrics = objective(
                logits, q[i : i + b], y[i : i + b], ref[i : i + b], method
            )
            loss.backward()
            history.append([*metrics.tolist(), opt.step(), loss.item()])
        model.save(folder)
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            train.persist(root, folder / f)
        values = measure(model, False, 128)
        write_gz(
            dest,
            dict(
                meta=meta,
                weight=sha(folder / "adapter_model.safetensors"),
                history=history,
                values=values,
            ),
        )
        train.persist(root, dest)
        print(name, len(values), round(monotonic() - start, 1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=train.SEEDS)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    bank = Policies("275m", args.device)
    data = lesson()
    for seed in args.seeds:
        run(bank, data, seed)
    print("Credit complete", flush=True)


if __name__ == "__main__":
    main()
