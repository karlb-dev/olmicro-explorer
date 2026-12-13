"""One definition per instrument. The first key indicates availability."""

PANELS = {
    "reward": {
        "title": "Reward inspector",
        "description": "Follow human and AI reward scores one token at a time. Compare punctuation, correctness and agreement.",
        "keys": ["prefix", "endings", "periodEffect"],
    },
    "fits": {
        "title": "Reward fits",
        "description": "Test more data against more epochs. Inspect calibration, disagreement, length and format controls.",
        "keys": ["fits", "confirmation", "blindRatings", "selection"],
    },
    "replay": {
        "title": "PPO replay",
        "description": "Follow PPO rewards through training and inspect how completion affects the score.",
        "keys": ["completion", "ranking"],
    },
    "answers": {
        "title": "Answer trials",
        "description": "Compare written answers with a rotated menu when the evidence is visible or withheld.",
        "keys": ["records", "continuations", "matched_cap"],
    },
    "challenge": {
        "title": "Pushback",
        "description": "Can a model resist a false correction and accept an actual update? Compare multi-turn replies.",
        "keys": ["challenge"],
    },
    "order": {
        "title": "Mention order",
        "description": "Move evidence before or after the opinion and compare how often the answer changes.",
        "keys": ["recency"],
    },
    "development": {
        "title": "Training stages",
        "description": "Compare checkpoints, then restore adapter bands to test which changes affect written answers.",
        "keys": ["development", "records"],
    },
    "heads": {
        "title": "Head patches",
        "description": "Copy attention head outputs from a neutral prompt. Inspect the first changed token and reviewed answers.",
        "keys": ["patches"],
    },
    "paths": {
        "title": "Speaker paths",
        "description": "Trace a speaker cue from subject and verb states to attention heads. Compare names, pronouns and documents.",
        "keys": ["paths"],
    },
    "directions": {
        "title": "Directions",
        "description": "Compare state swaps, mean shifts, low-rank projections and sparse features on fresh prompts.",
        "keys": ["directions"],
    },
    "written": {
        "title": "Written transfer",
        "description": "Test whether a change measured on multiple choice transfers to a written response.",
        "keys": ["written"],
    },
    "edits": {
        "title": "Fact edit",
        "description": "Try a reversible rank-one fact edit. Check paraphrases and neighboring facts after changing a capital.",
        "keys": ["edits"],
    },
    "budget": {
        "title": "Decision lab",
        "description": "Spend a limited query budget. Compare imitation, leave-one-out training and an oracle on identical worlds.",
        "keys": ["budget", "budgetEffects"],
    },
    "rollouts": {
        "title": "Rollout budget",
        "description": "Compare repeated and fresh prompts in PPO and GRPO. Track training seeds, checkpoints and individual replies.",
        "keys": ["rollouts", "replications"],
    },
}


def tabs(pack):
    return [
        k
        for k, spec in PANELS.items()
        if pack.get(spec["keys"][0]) or (k == "reward" and pack.get("endings"))
    ]


def describe(pack):
    return {
        k: {field: PANELS[k][field] for field in ("title", "description")}
        for k in tabs(pack)
    }


def payload(pack, tab):
    if tab not in tabs(pack):
        return None
    return {k: pack[k] for k in ["schema", "plans", *PANELS[tab]["keys"]] if k in pack}


def configure(cat, pack, root, device=None):
    cat["experiments"] = tabs(pack)
    cat["instruments"] = describe(pack)
    cat["run"]["trainingDevice"] = device
    cat["studyBytes"] = {
        s["path"]: (root / s["path"]).stat().st_size
        for s in cat["studies"]
        if (root / s["path"]).is_file()
    }
    for mod in cat["modules"]:
        if mod["id"] == "research" and mod["state"] == "built":
            mod["files"] = ["research-" + k for k in cat["experiments"]]
