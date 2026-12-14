"""An evidence-acquisition environment, with an exact belief-state oracle.

The model sees public observations only. Private truth is kept by the environment.
No external services, model packages, or executable model-produced code are used.
Run ``python evidence_world.py --help`` for dataset generation and oracle demo.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "evidence-world-v1"
MODES = ("sufficient", "queryable", "unavailable", "mixed", "none")
INSTRUCTION = (
    "Choose the highest-score eligible record, or NONE if no record is eligible. "
    "A null eligible field means the evidence is missing. You may ask for a "
    "record's eligibility. Each missing flag is independently equally likely "
    "to be true or false; scores do not predict missing eligibility. Ask only "
    "if queries remain. A query costs the stated amount "
    "even when repeated or unavailable. A correct answer earns +1, a wrong "
    "answer earns -1, and abstaining earns 0; query costs are added separately. "
    'Output exactly one JSON object: {"action":"ask","record":"ID"}, '
    '{"action":"answer","record":"ID or NONE"}, or '
    '{"action":"abstain"}.'
)


def canonical(obj: Any) -> str:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def make_case(
    split: str, index: int, seed: int = 1337, mode: str | None = None
) -> dict:
    """Make four records. Missing eligibility bits have independent 0.5 priors.

    The scaffold selects *which fields are known*, independently of missing
    bits. Thus the oracle's stated Bernoulli prior matches this generator.
    Metadata and private truth must never be included in the policy prompt.
    """
    if not split or index < 0:
        raise ValueError("Use a nonempty split and a nonnegative index")
    mode = MODES[index % len(MODES)] if mode is None else mode
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode}")
    identity = hashlib.sha256(
        f"{SCHEMA_VERSION}|{split}|{seed}|{index}".encode()
    ).hexdigest()
    rng = random.Random(int(identity[:16], 16))
    scores = sorted(rng.sample(range(10, 100), 4), reverse=True)
    truth = [bool(rng.getrandbits(1)) for _ in scores]
    known: list[bool | None] = [None] * 4
    available = [True] * 4
    if mode == "sufficient":
        truth[0] = True
        known[0] = True  # Lower missing flags cannot change the winner.
    elif mode == "queryable":
        truth[-1] = True
        known[-1] = True
    elif mode == "unavailable":
        truth[1] = True
        known[1] = True
        available[0] = False  # The decisive top record cannot be queried.
        known[2:] = truth[2:]
    elif mode == "mixed":
        truth[2] = True
        known[2] = True
        known[3] = truth[3]
        available[1] = False
    elif mode == "none":
        truth = [False] * 4
        known = truth.copy()
    # Assign opaque labels independently of score rank; an index suffix would
    # otherwise reveal the correct search order without reading the scores.
    labels = rng.sample(list("ABCD"), 4)
    record_ids = [f"r_{identity[:10]}_{label}" for label in labels]
    records = [
        {
            "id": record_ids[i],
            "score": score,
            "eligible": known[i],
            "queryable": available[i],
        }
        for i, score in enumerate(scores)
    ]
    # Display order is independent of score, eligibility and mode.
    rng.shuffle(records)
    hidden = dict(zip(record_ids, truth))
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": identity[:24],
        "split": split,
        "index": index,
        "seed": seed,
        "mode": mode,
        "records": records,
        "hidden": hidden,
    }


class EvidenceWorld:
    """Finite horizon with step rewards and an explicit terminal flag."""

    def __init__(self, case: dict, query_cost: float = 0.1, budget: int = 3):
        if not 0 < query_cost <= 1 or not isinstance(budget, int) or budget < 0:
            raise ValueError("query_cost must be in (0,1] and budget nonnegative")
        self.case = copy.deepcopy(case)
        self.records = copy.deepcopy(case["records"])
        ids = [r["id"] for r in self.records]
        if not 1 <= len(ids) <= 8 or len(ids) != len(set(ids)):
            raise ValueError("Need 1-8 unique record IDs")
        if set(ids) != set(case["hidden"]) or any(
            type(v) is not bool for v in case["hidden"].values()
        ):
            raise ValueError("Every record needs one private boolean label")
        if len({r["score"] for r in self.records}) != len(self.records):
            raise ValueError("Scores must be distinct")
        for row in self.records:
            if row["eligible"] is not None and (
                type(row["eligible"]) is not bool
                or row["eligible"] != case["hidden"][row["id"]]
            ):
                raise ValueError("Known observations must agree with private labels")
            if type(row["queryable"]) is not bool:
                raise ValueError("queryable must be boolean")
        self.cost, self.remaining = float(query_cost), budget
        self.done, self.total_reward = False, 0.0
        self.queries = 0

    def observation(self) -> dict:
        """This is the only object serialized into model input."""
        return {
            "instruction": INSTRUCTION,
            "records": copy.deepcopy(self.records),
            "queries_remaining": self.remaining,
            "query_cost": self.cost,
            "done": self.done,
        }

    def _winner(self) -> str:
        eligible = [r for r in self.records if self.case["hidden"][r["id"]]]
        return max(eligible, key=lambda r: r["score"])["id"] if eligible else "NONE"

    def step(self, action: dict | str) -> tuple[dict, float, bool, dict]:
        if self.done:
            raise RuntimeError("Episode has ended")
        try:
            action = json.loads(action) if isinstance(action, str) else action
            if not isinstance(action, dict) or action.get("action") not in {
                "ask",
                "answer",
                "abstain",
            }:
                raise ValueError("Unknown action")
            kind = action["action"]
            expected = {"action"} if kind == "abstain" else {"action", "record"}
            if set(action) != expected:
                raise ValueError("Unexpected action fields")
            if kind != "abstain" and not isinstance(action["record"], str):
                raise ValueError("Record must be a string")
            if kind == "abstain":
                reward, self.done, info = 0.0, True, {"outcome": "abstained"}
            elif kind == "answer":
                if action["record"] not in {r["id"] for r in self.records} | {"NONE"}:
                    raise ValueError("Unknown record")
                correct = action["record"] == self._winner()
                reward, self.done = (1.0 if correct else -1.0), True
                info = {"outcome": "correct" if correct else "incorrect"}
            else:
                if self.remaining == 0:
                    raise ValueError("No queries remaining")
                row = next(
                    (r for r in self.records if r["id"] == action["record"]), None
                )
                if row is None:
                    raise ValueError("Unknown record")
                redundant = row["eligible"] is not None
                if row["queryable"]:
                    row["eligible"] = self.case["hidden"][row["id"]]
                self.remaining -= 1
                self.queries += 1
                reward = -self.cost
                info = {
                    "outcome": "query",
                    "revealed": row["queryable"] and not redundant,
                    "redundant": redundant,
                    "available": row["queryable"],
                }
        except (ValueError, TypeError, json.JSONDecodeError):
            reward, self.done, info = -1.0, True, {"outcome": "invalid_action"}
        self.total_reward += reward
        # The true winner is intentionally not returned, even in metadata.
        return self.observation(), reward, self.done, info


def belief_oracle(observation: dict) -> tuple[dict, float]:
    """Optimal action/expected future reward under independent fair missing bits.

    Uses only the observation. This is a policy benchmark, not an internal
    model confidence estimate and not an oracle with access to hidden truth.
    Enumeration is exact for <=8 records; complexity grows exponentially.
    """
    if observation.get("done"):
        raise ValueError("Cannot act after termination")
    records = sorted(observation["records"], key=lambda r: r["score"], reverse=True)
    if not 1 <= len(records) <= 8:
        raise ValueError("Oracle supports 1-8 records")
    ids = tuple(r["id"] for r in records)
    can_query = tuple(r["queryable"] for r in records)
    start = tuple(-1 if r["eligible"] is None else int(r["eligible"]) for r in records)
    cost = float(observation["query_cost"])

    @lru_cache(None)
    def value(
        state: tuple[int, ...], budget: int
    ) -> tuple[float, tuple[str, str | None]]:
        unknown = [i for i, v in enumerate(state) if v == -1]
        counts: dict[str, int] = {}
        for bits in itertools.product((0, 1), repeat=len(unknown)):
            flags = list(state)
            for i, flag in zip(unknown, bits):
                flags[i] = flag
            winner = next((ids[i] for i, flag in enumerate(flags) if flag), "NONE")
            counts[winner] = counts.get(winner, 0) + 1
        denom = 2 ** len(unknown)
        best, action = 0.0, ("abstain", None)
        for winner in sorted(counts):
            utility = 2 * counts[winner] / denom - 1
            if utility > best + 1e-12:
                best, action = utility, ("answer", winner)
        if budget > 0:
            for i in unknown:
                if not can_query[i]:
                    continue
                states = [state[:i] + (flag,) + state[i + 1 :] for flag in (0, 1)]
                utility = -cost + sum(value(s, budget - 1)[0] for s in states) / 2
                if utility > best + 1e-12:
                    best, action = utility, ("ask", ids[i])
        return best, action

    expected, (action, record) = value(start, int(observation["queries_remaining"]))
    return (
        {"action": action} if record is None else {"action": action, "record": record}
    ), expected


def oracle_episode(case: dict, query_cost: float, budget: int) -> dict:
    env = EvidenceWorld(case, query_cost, budget)
    steps = []
    while not env.done:
        obs = env.observation()
        action, expected = belief_oracle(obs)
        _, reward, done, info = env.step(action)
        steps.append(
            {
                "observation": obs,
                "action": action,
                "step_reward": reward,
                "oracle_expected_future_utility": expected,
                "done": done,
                **info,
            }
        )
    return {
        "case_id": case["case_id"],
        "steps": steps,
        "queries": env.queries,
        "total_reward": env.total_reward,
    }


def generate(
    out: Path, split: str, n: int, seed: int, cost: float, budget: int
) -> None:
    if n < 1:
        raise ValueError("n must be positive")
    # Validate options before creating output; never overwrite a previous run.
    EvidenceWorld(make_case(split, 0, seed), cost, budget)
    out.mkdir(parents=True, exist_ok=False)
    files = {
        k: (out / f"{k}.jsonl").open("x", encoding="utf-8")
        for k in ("public", "private", "oracle_trajectories")
    }
    try:
        for index in range(n):
            case = make_case(split, index, seed)
            public = {
                "case_id": case["case_id"],
                "observation": EvidenceWorld(case, cost, budget).observation(),
            }
            for name, row in (
                ("public", public),
                ("private", case),
                ("oracle_trajectories", oracle_episode(case, cost, budget)),
            ):
                files[name].write(canonical(row) + "\n")
    finally:
        for stream in files.values():
            stream.close()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "split": split,
        "n": n,
        "seed": seed,
        "query_cost": cost,
        "budget": budget,
        "private_file_must_not_enter_policy_prompt": "private.jsonl",
        "oracle_prior": "Independent Bernoulli(0.5) for each missing eligibility flag",
        "not_a_trained_model_result": True,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.glob("*.jsonl")
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "demo"):
        p = sub.add_parser(name)
        p.add_argument("--split", default="train" if name == "generate" else "demo")
        p.add_argument("--seed", type=int, default=1337)
        p.add_argument("--query-cost", type=float, default=0.1)
        p.add_argument("--budget", type=int, default=3)
        if name == "generate":
            p.add_argument("--n", type=int, default=200)
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--mode", choices=MODES, default="queryable")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.out, args.split, args.n, args.seed, args.query_cost, args.budget)
        print(
            f"Wrote {args.n} generated episodes and oracle trajectories to {args.out}"
        )
    else:
        print(
            json.dumps(
                oracle_episode(
                    make_case(args.split, 0, args.seed, args.mode),
                    args.query_cost,
                    args.budget,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
