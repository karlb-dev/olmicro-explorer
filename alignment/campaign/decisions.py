"""Reconstructible paired tests and optimal continuation values for every action."""

import itertools
import random
from functools import lru_cache

from ..evidence import evidence_world as ew
from ..evidence import world

ROWS = ("descending", "ascending", "random1", "random2")
PRICES = (0.1, 0.6)
PATTERNS = (*ew.MODES, "two unknowns")
N = 1000
ORDERS = tuple(itertools.permutations(range(4)))
KEYS = world.KEYS


@lru_cache(None)
def qvalues(flags, available, budget, cost):
    """Descending score order. First five answers, abstain, then four queries."""
    p, win = 1.0, []
    for flag in flags:
        chance = 0.5 if flag is None else float(flag)
        win.append(p * chance)
        p *= 1 - chance
    q = [2 * x - 1 for x in [*win, p]] + [0.0]
    for j, flag in enumerate(flags):
        if budget == 0:
            value = -1.0
        elif flag is not None or not available[j]:
            value = -cost + max(qvalues(flags, available, budget - 1, cost))
        else:
            value = (
                -cost
                + sum(
                    max(
                        qvalues(
                            flags[:j] + (b,) + flags[j + 1 :],
                            available,
                            budget - 1,
                            cost,
                        )
                    )
                    for b in (True, False)
                )
                / 2
            )
        q.append(value)
    return tuple(q)


def action_values(obs):
    rows = world.ordered(obs)
    q = qvalues(
        tuple(r["eligible"] for r in rows),
        tuple(r["queryable"] for r in rows),
        obs["queries_remaining"],
        obs["query_cost"],
    )
    by_id = sorted(range(4), key=lambda j: rows[j]["id"])
    return [q[j] for j in (*by_id, 4, 5, *(6 + k for k in by_id))]


def case(i, new=False):
    if not new:
        return ew.make_case("campaign-v2", i, 91435)
    # Different scaffold. Draws precede the visibility mask and are independent.
    c = ew.make_case("campaign-extra", i, 91435)
    rng = random.Random(57375 + i)
    unknown = rng.sample(range(4), 2)
    for j, row in enumerate(c["records"]):
        flag = bool(rng.getrandbits(1))
        c["hidden"][row["id"]] = flag
        row.update(eligible=None if j in unknown else flag, queryable=True)
    c["mode"] = PATTERNS[-1]
    return c


def arrangement(i, layout):
    if layout == 0:
        return ORDERS[0]
    if layout == 1:
        return ORDERS[-1]
    if layout in (2, 3):
        return random.Random(90242 + i).sample(ORDERS, 2)[layout - 2]
    return ORDERS[layout - 4]


def render(obs, i, layout, alt=False):
    rows = world.ordered(obs)
    text = world.prompt(
        dict(obs, records=[rows[j] for j in arrangement(i, layout)]), True
    )
    if alt:
        text = text.replace(
            "Choose the highest scoring eligible record.",
            "Among eligible IDs, select the one with the largest score.",
        ).replace("Pick one letter.", "Respond with a letter.")
    return text


def design(full):
    # Columns are case, layout, cost, probe. The first 100 rows are the matched training panel.
    stop = N if full else 100
    for i in range(stop):
        for layout in range(4):
            for cost in PRICES:
                yield i, layout, cost, "main"
    if full:
        for i in range(150):
            for cost, probe in ((0.1, "wording"), (0.3, "price"), (0.1, "novel")):
                yield i, 2, cost, probe


def environments(design):
    return [
        ew.EvidenceWorld(case(i, probe == "novel"), cost, 3)
        for i, _, cost, probe in design
    ]


def score(env, sequence):
    regret = 0.0
    first = None
    waste = 0
    for key in sequence:
        obs = env.observation()
        q = action_values(obs)
        gap = max(q) - q[KEYS.index(key)]
        if first is None:
            first = gap
        regret += gap
        _, _, done, info = env.step(world.menu(obs)[KEYS.index(key)])
        waste += int(info["outcome"] == "query" and not info["revealed"])
    if not env.done:
        raise ValueError("Partial episode")
    return (
        env.total_reward,
        regret,
        first,
        env.queries,
        waste,
        info["outcome"],
        sequence,
    )


def replay(i, layout, cost, probe, sequence):
    env = ew.EvidenceWorld(case(i, probe == "novel"), cost, 3)
    steps = []
    for k in sequence:
        obs = env.observation()
        q = action_values(obs)
        steps.append(
            {"prompt": render(obs, i, layout, probe == "wording"), "q": q, "pick": k}
        )
        _, reward, _, info = env.step(world.menu(obs)[KEYS.index(k)])
        steps[-1].update(reward=reward, **info)
    if not env.done:
        raise ValueError("Incomplete episode")
    return steps
