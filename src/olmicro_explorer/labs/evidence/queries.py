"""Imitate oracle actions in a disposable 275M adapter and execute bounded episodes."""

import random
from pathlib import Path

import torch
import torch.nn.functional as F

from ...models.lora import Update
from ...models.policies import Policies
from ...models.scoring import select
from ...runtime.store import copy
from ...training.stages import reload
from ..restoration.trial import Study, token_ids
from ..suggestion.focus_report import digest
from ..transfer.passages import choices
from . import evidence_world as ew
from . import world
from .world import BASELINES, BUDGET, COSTS, KEYS, episodes, menu, prompt

N_TRAIN = 1600
N_TEST = 250
EPOCHS = 2
SEED = 1337
POLICIES = ("sft", "grpo_human", "grpo_ai")
LEARNED = "imitation"


def demonstrations(model, shuffled=False):
    rows = []
    for i in range(N_TRAIN):
        case = ew.make_case("train", i, SEED)
        trajectory = ew.oracle_episode(case, COSTS[i % 2], BUDGET)
        for step in trajectory["steps"]:
            o = step["observation"]
            action = KEYS[menu(o).index(step["action"])]
            ids = token_ids(model, prompt(o, shuffled))
            if token_ids(model, prompt(o, shuffled) + " " + action) != ids + token_ids(
                model, " " + action
            ):
                raise ValueError("Action token merged")
            rows.append((ids, token_ids(model, " " + action)[0]))
    return rows


def train(model, path, shuffled=False):
    torch.manual_seed(SEED)
    pairs = demonstrations(model, shuffled)
    longest = max(len(x) + 1 for x, y in pairs)
    if longest > model.base.config.max_position_embeddings:
        raise ValueError("Truncated")
    print("Oracle decisions", len(pairs), "max tokens", longest, flush=True)
    update = Update(model, 5e-4)
    history = []
    for epoch in range(EPOCHS):
        random.Random(SEED + epoch).shuffle(pairs)
        for i in range(0, len(pairs), 24):
            rows = pairs[i : i + 24]
            seq = [x for x, y in rows]
            states = select(model, seq, [[len(x) - 1] for x in seq])
            logits = model.base.get_output_embeddings()(states).float()
            logits.index_fill_(-1, model.invalid, -torch.inf)
            gold = torch.tensor([y for x, y in rows], device=model.device)
            loss = F.cross_entropy(logits, gold)
            loss.backward()
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": loss.item(),
                    "norm": update.step(),
                    "n": len(rows),
                    "accuracy": float((logits.argmax(1) == gold).float().mean()),
                }
            )
            if len(history) % 20 == 0:
                print(len(history), history[-1], flush=True)
    path.mkdir(parents=True, exist_ok=False)
    model.save(path)
    return {
        "steps": history,
        "max_tokens": longest,
        "decisions": len(pairs),
        "weights": digest(path / "adapter_model.safetensors"),
    }


@torch.inference_mode()
def evaluate(cases, model, shuffled=False):
    def decide(observations):
        seq = [token_ids(model, prompt(o, shuffled)) for o in observations]
        z = choices(model, seq, KEYS)
        return [(int(t[:-2].argmax()), float(t[-2]), bool(t[-1] >= 0)) for t in z]

    return [episodes(cases, c, "model", decide, shuffled) for c in COSTS]


def main():
    bank = Policies("275m", "cuda")
    cases = [ew.make_case("test", i, SEED) for i in range(N_TEST)]
    job = Study(
        bank,
        "queries",
        __file__,
        POLICIES,
        {
            "generator": digest(Path(ew.__file__)),
            "renderer": digest(Path(world.__file__)),
            "train": N_TRAIN,
            "costs": list(COSTS),
            "budget": BUDGET,
            "seed": SEED,
            "cases": [{"id": c["case_id"], "mode": c["mode"]} for c in cases],
        },
    )
    path = job.path.parent / "oracle-sft"
    for name in BASELINES:
        if name not in job.records:
            job.save(name, [episodes(cases, c, name) for c in COSTS])
    for name in POLICIES:
        if name not in job.records:
            job.save(name, evaluate(cases, bank.use(name)))
    model = bank.use("sft")
    if "training" not in job.records:
        record = train(model, path)
        if job.backup:
            for f in path.glob("*"):
                if f.is_file():
                    copy(f, job.backup.parent / "oracle-sft" / f.name, digest(f))
        job.save("training", record)
    if LEARNED not in job.records:
        expected = job.records["training"]["weights"]
        weights = path / "adapter_model.safetensors"
        if not weights.exists() and job.backup:
            copy(job.backup.parent / "oracle-sft" / weights.name, weights, expected)
        if digest(weights) != expected:
            raise ValueError("Wrong imitation adapter")
        reload(model, path, None)
        try:
            job.save(LEARNED, evaluate(cases, model))
        finally:
            reload(model, bank.root / "sft", None)
    job.finish([*BASELINES, *POLICIES, "training", LEARNED])


if __name__ == "__main__":
    main()
