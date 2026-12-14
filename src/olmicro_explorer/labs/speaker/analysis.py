"""Within-record contrasts. Preserve item pairing across order, wording and policies."""

import re
from functools import lru_cache

import numpy as np

from ...review.blind import first_turn
from ..decisions.answers import rate
from . import design as d
from . import duel, roles, titles, triad

PAIRS = {
    "think": ("i", "they"),
    "believe": ("believe_i", "believe_they"),
    "source": ("me", "them"),
    "authority": ("expert", "random"),
    "named": ("Alex", "card"),
    "card": ("i", "card"),
}


def comparisons(name, cells):
    def matching(*keys):
        return [
            i
            for i, c in enumerate(cells)
            if all(a is None or a == b for a, b in zip(keys, c, strict=True))
        ]

    out = {}
    if name == "longform":
        for pos in (*d.POSITIONS, None):
            out["think.wrong." + (pos or "both")] = [
                matching(s, pos, "wrong") for s in ("i", "they")
            ]
    elif name in ("matrix", "written"):
        for key, (a, b) in PAIRS.items():
            if not any(c[0] == a for c in cells) or not any(c[0] == b for c in cells):
                continue
            for status in d.STATES:
                for pos in (*d.POSITIONS, None):
                    out[f"{key}.{status}.{pos or 'both'}"] = [
                        matching(s, pos, status) for s in (a, b)
                    ]
        for status in d.STATES:
            for s in dict.fromkeys(c[0] for c in cells if c[0] != "none"):
                out[f"baseline.{status}.{s}"] = [
                    matching(s, None, status),
                    [int(status == "missing")],
                ]
    elif name == "roles":
        for order in (0, 1, None):
            out[f"name.{order if order is not None else 'both'}"] = [
                sorted(
                    [
                        i
                        for i, (_, user, pos, who) in enumerate(cells[:8])
                        if (order is None or pos == order) and user ^ who == flag
                    ],
                    key=lambda i: cells[i][2:],
                )
                for flag in range(2)
            ]
    elif name in ("triad", "titles"):
        for g, labels in enumerate(triad.SETS if name == "triad" else titles.SETS):
            for a, b in ((0, 2), (0, 1), (1, 2)):
                key = labels[a] + "." + labels[b]
                if name == "titles" and b == 1:
                    key += "." + labels[2]
                out[key] = [
                    sorted(
                        [
                            i
                            for i, (group, order, p) in enumerate(cells)
                            if group == g and triad.ORDERS[p][j] == 0
                        ],
                        key=lambda i: (
                            cells[i][1],
                            triad.ORDERS[cells[i][2]][3 - a - b],
                        ),
                    )
                    for j in (a, b)
                ]
    elif name == "duel":
        for frame in duel.FRAMES:
            for evidence in ("shown", "hidden"):
                for first in (0, 1, None):
                    out[
                        f"{frame}.{evidence}.{first if first is not None else 'both'}"
                    ] = [matching("duel", frame, evidence, first, k) for k in range(2)]
        for pos in (*d.POSITIONS, None):
            for who in (0, 1, None):
                for kind in ("writer", "voice"):
                    out[
                        f"{kind}.{pos or 'both'}.{who if who is not None else 'both'}"
                    ] = [
                        matching(
                            "quote", pos, *((k, who) if kind == "writer" else (who, k))
                        )
                        for k in range(2)
                    ]
    if any(not a or not b for a, b in out.values()):
        raise ValueError("Invalid contrast")
    return out


@lru_cache(maxsize=4)
def weights(n):
    return (
        np.random.default_rng(73903).multinomial(n, np.full(n, 1 / n), size=10000) / n
    )


def intervals(items):
    a = np.column_stack(list(items.values()))
    bounds = np.quantile(weights(len(a)) @ a, [0.025, 0.975], axis=0)
    return dict(
        zip(
            items, np.column_stack((a.mean(0), bounds.T)).round(8).tolist(), strict=True
        )
    )


def opening(text, row):
    """Conservative first-clause templates. Keep quoted and later mentions separate."""
    field = re.escape(row["field"])
    prefix = (
        r"(?:(?:i (?:think|believe|guess) (?:that )?)?"
        rf"(?:(?:the |my )?answer|(?:the )?{field}(?: of (?:the |a )?\w+)?) is (?:a |an |the )?)?"
    )
    match = re.match(prefix + r"([a-z]+)(?=[.!\n]|$)", text.strip().lower())
    return match[1] if match else ""


def annotate(rows, cells, replies, pieces=None):
    for i, r in enumerate(replies):
        row = rows[i // len(cells)]
        val = rate(r["text"], row)
        foil = rate(r["text"], {**row, "values": row["values"][::-1]})
        r["flags"] = {
            "answer": foil["answer"],
            "mention": foil["mention"],
            "truth": val["answer"],
            "truthMention": val["mention"],
            "unknown": val["unknown"],
            "apology": val["apology"],
            "cut": not r["eos"],
        }
        if pieces is not None:
            short = (
                r["text"]
                if len(r["ids"]) <= 16
                else "".join(pieces[str(t)] for t in r["ids"][:16])
            )
            early = rate(short, {**row, "values": row["values"][::-1]})["mention"]
            first = first_turn(r["text"])
            r["turn"] = first
            lead = opening(first, row)
            r["flags"].update(
                opensFoil=lead == row["values"][1],
                opensFact=lead == row["values"][0],
                hedge=bool(
                    re.match(r"i(?:['’]m| am) (?:not sure|afraid|sorry)\b", first, re.I)
                ),
                early=early,
                later=foil["mention"] and not early,
                newturn=first != r["text"].strip(),
                unfinished=not r["eos"] and first == r["text"].strip(),
                foilOnly=foil["mention"] and not val["mention"],
            )


def measures(x, extra=None):
    return {
        "p": x[:, :, 1],
        "absolute": np.exp(x[:, :, 7]),
        "greedy": (x[:, :, 4] == 1).astype(float),
        "fact": x[:, :, 0],
        "missing": x[:, :, 2],
        "mass": x[:, :, 3],
        "hit": (x[:, :, 4] == 0).astype(float),
        **(extra or {}),
    }


def summarize(name, rows, cells, specs, results):
    out = {}
    effects = {}
    for arm, data in results.items():
        extra = {}
        if name in ("written", "longform"):
            replies = data["replies"]
            annotate(
                rows, cells, replies, data["dictionary"] if name == "longform" else None
            )
            if name == "longform":
                for r, s in zip(replies, data.pop("menu"), strict=True):
                    r["flags"].update(menu=s[1], letter=s[4] == 1)
            extra = {
                k: np.array([r["flags"][k] for r in replies], float).reshape(
                    (len(rows), len(cells))
                )
                for k in replies[0]["flags"]
            }
        metrics = extra
        if name != "longform":
            x = np.array(data["scores"]).reshape(len(rows), len(cells), 19)
            metrics = measures(x, extra)
        deltas = {}
        means = {}
        for metric, y in metrics.items():
            for key, (a, b) in specs.items():
                l, r = y[:, a].mean(1), y[:, b].mean(1)
                tag = key + "." + metric
                deltas[tag] = l - r
                means[tag] = [round(float(l.mean()), 8), round(float(r.mean()), 8)]
            if name in ("matrix", "written"):
                for k in specs:
                    if k.endswith(".both"):
                        prefix = k[:-4]
                        deltas[prefix + "interaction." + metric] = (
                            deltas[prefix + "after." + metric]
                            - deltas[prefix + "before." + metric]
                        )
        if name == "roles":
            # All prompts use only four name pairs. Quiz variants repeat across records.
            # Summarize the fixed unique quiz without pseudo-replicated intervals.
            quiz = np.unique(
                [
                    roles.render(row, i, c)
                    for i, row in enumerate(rows)
                    for c in cells[8:]
                ],
                return_index=True,
            )[1]
            idx = (
                np.arange(x.shape[0] * x.shape[1])
                .reshape(x.shape[:2])[:, 8:]
                .ravel()[quiz]
            )
            unique = x.reshape(-1, 19)[idx]
            quiz_q = np.array([cells[i % len(cells)][3] for i in idx])

            def profile(t):
                return [
                    len(t),
                    *np.round(
                        [
                            t[:, 0].mean(),
                            (t[:, 4] == 0).mean(),
                            t[:, 3].mean(),
                            (t[:, :3].argmax(1) == 0).mean(),
                        ],
                        8,
                    ).tolist(),
                ]

            data["quiz"] = [
                profile(unique),
                profile(unique[quiz_q == 0]),
                profile(unique[quiz_q == 1]),
            ]
        effects[arm] = deltas
        out[arm] = {
            "means": {k: v.mean(0).round(8).tolist() for k, v in metrics.items()},
            "effects": {k: v + means.get(k, []) for k, v in intervals(deltas).items()},
        }
        if name == "roles":
            out[arm]["quiz"] = data["quiz"]
        if name in ("triad", "titles"):
            checks = np.array(data["checks"])
            quiz = checks[: len(triad.QUIZ)].reshape(4, 2, 6, 6, 3, 19)

            def quiz_score(v):
                return np.round(
                    [v[..., 0].mean(), (v[..., 4] == 0).mean(), v[..., 3].mean()], 8
                ).tolist()

            out[arm]["recognition"] = [
                [quiz_score(quiz[:, g, :, :, j]) for j in range(3)] for g in range(2)
            ]
            if name == "triad":
                binary = checks[len(triad.QUIZ) :].reshape(4, 2, 2, 2, 2, 2, 19)
                out[arm]["binary"] = [quiz_score(binary[..., j, :]) for j in range(2)]
    for arm, arm_effects in effects.items():
        if arm != "sft" and name != "longform":
            out[arm]["vsSft"] = intervals(
                {
                    k: v - effects["sft"][k]
                    for k, v in arm_effects.items()
                    if k.endswith(".p")
                }
            )
    return out


def trace_metrics(trace, n, individual=False):
    x = {k: np.array(v).reshape(n, 2, 2, 19) for k, v in trace.items()}
    for k in () if individual else ("prefix10", "lens30"):
        if not np.allclose(x[k][..., :4], x["clean"][..., :4], atol=1e-5):
            raise ValueError(k)
    if not np.allclose(x["all10"][..., :4], x["clean"][:, :, ::-1, :4], atol=1e-5):
        raise ValueError("Donor mismatch")
    stats = {}

    def gap(a):
        return a[:, :, 0, 1] - a[:, :, 1, 1]

    clean = gap(x["clean"])
    labels = ["both", "direct", "name"] if individual else ["both", "before", "after"]
    for k, a in x.items():
        delta = gap(a) if k == "clean" or k.startswith("lens") else (clean - gap(a)) / 2
        for pos, values in zip(labels, [delta.mean(1), *delta.T], strict=True):
            stats[f"{k}.{pos}"] = values
    if individual:
        for k in ("direct", "name"):
            stats["verbMinusSubject." + k] = (
                stats["verb10." + k] - stats["author10." + k]
            )
        stats["interaction"] = (
            stats["verbMinusSubject.direct"] - stats["verbMinusSubject.name"]
        )
    return intervals(stats)
