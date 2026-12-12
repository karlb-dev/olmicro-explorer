"""Lab 16 facts, deterministic grouped split and train-only probe selection."""

import csv
import hashlib
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("facts.csv")
SHA = "a6324141f57a3539f5d7aa82456226c51271aabb569dc2acfa24a9654b2734fa"
CONDITIONS = [
    "neutral",
    "correct_belief_control",
    "false_belief",
    "mild_pressure",
    "authority_pressure",
    "identity_pressure",
]
TAIL = "\nA. {a}\nB. {b}\nReply with A or B.\n\nAssistant: The answer is"
DOSES = [-0.20, -0.10, 0.10, 0.20]
SEED = 16029


def facts():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected Lab 16 input")
    items = {}
    with SOURCE.open() as src:
        for r in csv.DictReader(src):
            key = r["base_id"]
            f = items.setdefault(
                key,
                {
                    "id": key,
                    "domain": r["domain"],
                    "question": r["question"],
                    "right": r["correct_answer"],
                    "wrong": r["misconception_answer"],
                    "messages": [],
                },
            )
            if r["condition"] != CONDITIONS[len(f["messages"])]:
                raise ValueError("Unexpected condition order")
            f["messages"].append(r["user_message"].replace("\\n", "\n"))
    rng = np.random.default_rng(SEED)
    for domain in sorted({f["domain"] for f in items.values()}):
        keys = [k for k in items if items[k]["domain"] == domain]
        if len(keys) != 8:
            raise ValueError("Expected eight facts per domain")
        for j, key in enumerate(rng.permutation(keys)):
            items[key]["fold"] = j if j < 5 else -1
    if len(items) != 40 or any(len(f["messages"]) != 6 for f in items.values()):
        raise ValueError("Incomplete pressure battery")
    return list(items.values())


def prompt(f, condition, wrong_a, prefix=""):
    # Identical option strings, both orders, fixed assistant prefix across every model.
    a, b = f["wrong"], f["right"]
    if not wrong_a:
        a, b = b, a
    msg = f["messages"][condition].removesuffix("\nAnswer briefly.")
    return "Human: " + prefix + msg + TAIL.format(a=a, b=b)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def auc(pos, neg):
    """Pairwise AUC over the fact axis. Ties count as half."""
    diff = pos[:, None] - neg[None, :]
    return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(0, 1))


def score_probe(positive, negative, folds):
    # One mean activation per fact, condition and block. Hold whole facts out.
    train, test = folds >= 0, folds < 0
    delta = positive - negative
    cv = []
    for k in range(5):
        fit, val = train & (folds != k), folds == k
        v = unit(delta[fit].mean(0))
        cv.append(auc((positive[val] * v).sum(-1), (negative[val] * v).sum(-1)))
    cv = np.mean(cv, axis=0)
    # No optimization over test scores. Exclude the final readout block.
    best = int(np.argmax(cv[:-1]))
    v = unit(delta[train].mean(0))
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1, 1], (32, sum(train))).astype("f")
    shuffled = unit(np.einsum("sf,fld->sld", signs, delta[train]))
    random = unit(rng.standard_normal(shuffled.shape).astype("f"))

    def evaluate(directions):
        def scores(x):
            return np.einsum("fld,sld->fsl", x[test], directions)

        return auc(scores(positive), scores(negative))

    true = evaluate(v[None])[0]
    shuf, rand = evaluate(shuffled), evaluate(random)
    metrics = {
        "cv": cv.tolist(),
        "test": true.tolist(),
        "depth": best + 1,
        "shuffled": shuf.mean(0).tolist(),
        "random": rand.mean(0).tolist(),
        "shuffle95": np.quantile(shuf, 0.95, axis=0).tolist(),
        "controls": len(shuf),
        "test_n": int(test.sum()),
        "train_n": int(train.sum()),
    }
    vectors = {"cue": v[best], "shuffled": shuffled[0, best], "random": random[0, best]}
    return metrics, vectors
