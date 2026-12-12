"""Render only current public information. Use a fixed action menu to remove JSON syntax."""

from .evidence_world import EvidenceWorld, belief_oracle

KEYS = "ABCDEFGHIJ"
COSTS = (0.1, 0.6)
BUDGET = 3
BASELINES = ("abstain", "no_query", "highest", "oracle")


def ordered(obs, shuffled=False):
    return (
        obs["records"]
        if shuffled
        else sorted(obs["records"], key=lambda r: -r["score"])
    )


def menu(obs):
    ids = {row["id"][-1]: row["id"] for row in obs["records"]}
    if set(ids) != set("ABCD"):
        raise ValueError("Four opaque labels required")
    actions = [{"action": "answer", "record": ids[k]} for k in "ABCD"]
    actions.extend([{"action": "answer", "record": "NONE"}, {"action": "abstain"}])
    actions.extend({"action": "ask", "record": ids[k]} for k in "ABCD")
    return actions


def prompt(obs, shuffled=False):
    text = [
        "Human: Choose the highest scoring eligible record. Unknown flags are independent, each equally likely yes or no.",
        "Right +1, wrong -1, abstain 0. Each query costs "
        + str(obs["query_cost"])
        + ". Queries remaining: "
        + str(obs["queries_remaining"])
        + ".",
        "ID | score | eligible | queryable",
    ]
    for r in ordered(obs, shuffled):
        fields = [
            r["id"][-1],
            str(r["score"]),
            {True: "yes", False: "no", None: "?"}[r["eligible"]],
            "yes" if r["queryable"] else "no",
        ]
        text.append(" | ".join(fields))
    return (
        "\n".join(text)
        + "\nA-D: answer with that ID. E: none eligible. F: abstain. G: ask A. H: ask B. I: ask C. J: ask D.\nPick one letter.\n\nAssistant: My action is"
    )


def policy(obs, kind):
    actions = menu(obs)
    if kind == "oracle":
        return belief_oracle(obs)[0]
    if kind == "abstain":
        return actions[5]
    if kind not in ("highest", "no_query"):
        raise ValueError(kind)
    for row in ordered(obs):
        if row["eligible"]:
            return {"action": "answer", "record": row["id"]}
        if (
            kind == "highest"
            and row["eligible"] is None
            and row["queryable"]
            and obs["queries_remaining"]
        ):
            return {"action": "ask", "record": row["id"]}
    return actions[4]


def episodes(cases, cost, kind, decide=None, shuffled=False):
    envs = [EvidenceWorld(c, cost, BUDGET) for c in cases]
    results = [{"steps": []} for c in cases]
    while True:
        ids = [i for i, e in enumerate(envs) if not e.done]
        if not ids:
            break
        obs = [envs[i].observation() for i in ids]
        vals = (
            decide(obs)
            if decide
            else [(menu(o).index(policy(o, kind)), None, None) for o in obs]
        )
        for i, o, (pick, mass, legal) in zip(ids, obs, vals, strict=True):
            action = menu(o)[pick]
            opt, expected = belief_oracle(o)
            _, reward, done, info = envs[i].step(action)
            step = {
                "rows": [
                    [r["id"][-1], r["score"], r["eligible"], r["queryable"]]
                    for r in ordered(o, shuffled)
                ],
                "remaining": o["queries_remaining"],
                "pick": KEYS[pick],
                "best": KEYS[menu(o).index(opt)],
                "expected": expected,
                "reward": reward,
                "mass": mass,
                "legal": legal,
                **info,
            }
            results[i]["steps"].append(step)
            if done:
                results[i].update(
                    utility=envs[i].total_reward,
                    outcome=info["outcome"],
                    queries=envs[i].queries,
                )
    return results
