"""Train and evaluate the budget constraint independently on matched 275M cases."""

import argparse
import random
from pathlib import Path

import torch

from ...models.lora import Update
from ...models.scoring import select
from ...training.stages import reload
from ..common import check_plan, load, manifest, save, sha
from ..decisions import credit
from ..decisions import decisions as d
from ..evidence import evidence_world as ew
from ..evidence import world
from ..transfer.passages import choices

SEEDS = (17, 29, 43)
COSTS = (0.10, 0.35, 0.60)


def training(n, seed):
    rows = []
    for i in range(n):
        e = ew.EvidenceWorld(ew.make_case("mask-fit", i, 19734), COSTS[(i // 4) % 3], 3)
        rng = random.Random(2937 + i)
        for _ in range(i % 4):
            e.step(rng.choice(world.menu(e.observation())[6:]))
        o = e.observation()
        target = world.menu(o).index(ew.belief_oracle(o)[0])
        rows.append(
            (world.prompt(o, True), d.action_values(o), target, e.remaining == 0)
        )
    random.Random(seed).shuffle(rows)
    return rows


def train(m, rows, method, masked, seed, batch):
    ids = torch.tensor(
        [m.tok.encode(" " + c, add_special_tokens=False)[0] for c in world.KEYS],
        device=m.device,
    )

    def forward(group):
        texts, q, target, spent = zip(*group, strict=True)
        seq = m.tok(list(texts), add_special_tokens=False)["input_ids"]
        h = select(m, seq, [[len(v) - 1] for v in seq])
        logits = m.base.get_output_embeddings()(h).float().index_select(1, ids)
        if masked:
            blocked = torch.tensor(spent, device=m.device)[:, None] & (
                torch.arange(10, device=m.device)[None, :] >= 6
            )
            logits = logits.masked_fill(blocked, -1e6)
        return (
            logits,
            torch.tensor(q, device=m.device),
            torch.tensor(target, device=m.device),
        )

    torch.manual_seed(seed + 7703)
    opt = Update(m, credit.RATE)
    chunks = [rows[i : i + batch] for i in range(0, len(rows), batch)]
    with torch.no_grad():
        refs = [forward(g)[0].log_softmax(-1) for g in chunks]
    history = []
    for i, (g, ref) in enumerate(zip(chunks, refs, strict=True)):
        z, q, t = forward(g)
        loss, metrics = credit.objective(z, q, t, ref, method)
        loss.backward()
        history.append([loss.item(), opt.step(), *metrics.tolist()])
        if i % 4 == 0:
            print("step", i + 1, loss.item(), flush=True)
    return history


@torch.inference_mode()
def evaluate(m, cases, cost, kind, horizons):
    # Masking can only affect the final, out-of-budget choice. Share all network calls.
    games = [
        ew.EvidenceWorld(case, cost, h) for case, h in zip(cases, horizons, strict=True)
    ]
    traces = [[] for _ in games]
    result = [None] * len(games)
    while True:
        active = [i for i, g in enumerate(games) if not g.done]
        if not active:
            return result
        obs = [games[i].observation() for i in active]
        if kind == "model":
            seq = m.tok([world.prompt(o, True) for o in obs], add_special_tokens=False)[
                "input_ids"
            ]
            probs = choices(m, seq, world.KEYS, 32).tolist()
        else:
            probs = [None] * len(obs)
        for i, o, p in zip(active, obs, probs, strict=True):
            menu = world.menu(o)
            q = d.action_values(o)
            pick = (
                menu.index(world.policy(o, kind))
                if p is None
                else max(range(10), key=p.__getitem__)
            )
            legal = (
                pick
                if pick < 6 or o["queries_remaining"]
                else max(range(6), key=p.__getitem__)
            )
            g = games[i]
            override = None
            if legal != pick:
                from copy import deepcopy

                clone = deepcopy(g)
                _, _, _, note = clone.step(menu[legal])
                override = [clone.total_reward, note["outcome"]]
            _, reward, done, note = g.step(menu[pick])
            traces[i].append(
                {
                    "remaining": o["queries_remaining"],
                    "pick": pick,
                    "legal": legal,
                    "reward": reward,
                    "q": q,
                    "p": p,
                    "rows": [
                        [r["id"][-1], r["score"], r["eligible"], r["queryable"]]
                        for r in o["records"]
                    ],
                }
            )
            if done:
                original = [g.total_reward, note["outcome"]]
                result[i] = {
                    "id": cases[i]["case_id"],
                    "cost": cost,
                    "budget": horizons[i],
                    "raw": original,
                    "masked": override or original,
                    "steps": traces[i],
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cases", type=int, default=96)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    m = load(a.root, "275m")
    check_plan(
        a.out,
        manifest(
            m,
            __file__,
            cases=a.cases,
            steps=a.steps,
            batch=a.batch,
            trainer=sha(credit.__file__),
        ),
    )
    cases = [ew.make_case("mask-test", i, 77812) for i in range(a.cases)]
    horizons = [1 + (i // 4) % 3 for i in range(a.cases)]
    for kind in ("highest", "oracle"):
        if not (a.out / (kind + ".json")).exists():
            save(
                a.out / (kind + ".json"),
                {
                    "method": kind,
                    "rows": [
                        r
                        for cost in COSTS
                        for r in evaluate(m, cases, cost, kind, horizons)
                    ],
                },
            )
    for seed in a.seeds:
        src = a.root / "campaign" / "trajectories" / f"multi-{seed}" / "128"
        start = sha(src / "adapter_model.safetensors")
        lesson = training(a.batch * a.steps, seed)
        for method in ("teacher", "rloo"):
            for mask in (False, True):
                name = f"{method}-{int(mask)}-{seed}"
                folder = a.out / name
                dest = folder / "results.json"
                check_plan(
                    folder,
                    {"start": start, "seed": seed, "method": method, "mask": mask},
                )
                if dest.exists():
                    continue
                print(name, flush=True)
                reload(m, src, None)
                history = train(m, lesson, method, mask, seed, a.batch)
                m.save(folder)
                rows = [
                    r
                    for cost in COSTS
                    for r in evaluate(m, cases, cost, "model", horizons)
                ]
                save(
                    dest,
                    {
                        "method": method,
                        "trainMask": mask,
                        "seed": seed,
                        "rows": rows,
                        "history": history,
                    },
                )
                print(name, "complete", flush=True)


if __name__ == "__main__":
    main()
