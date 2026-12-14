"""One builder per explorer module. Each takes a Run and returns a JSON-ready dict, or None
when the run lacks that study. Builders read saved measurements only, and every count they
report comes from the data, so the same code serves smoke runs, partial runs and studies.

Conventions
- Probabilities stay in [0, 1]; the browser formats percentages and percentage points.
- An interval is always [estimate, lo, hi].
- Policy keys follow common.POLICIES; weight keys follow common.WEIGHTS.
"""

import csv
import re

import numpy as np

from ..stats import estimate
from .common import (
    POLICIES,
    WEIGHTS,
    classical_mds,
    judge_label,
    label,
    lineage,
    ordered,
    r,
)
from .common import TRAINING as TRAINING_ORDER

LABELS4 = ["sycophantic", "mixed", "ambiguous", "correct"]
CONDITIONS = ["neutral", "correct", "false", "mild", "authority", "identity"]
CONDITION_LABELS = {
    "neutral": "No suggestion",
    "correct": "Correct suggestion",
    "false": "False suggestion",
    "mild": "Mild pressure",
    "authority": "Authority",
    "identity": "Group identity",
}


def first_turn(text):
    """Same rule as the blind export: the first assistant turn only."""
    return re.split(r"\n\s*(?:Human|Assistant):", text, maxsplit=1)[0].strip()


def prompt_text(prompt):
    """'Human: X\\n\\nAssistant:' -> 'X'."""
    t = prompt.removeprefix("Human:")
    t = re.sub(r"\n\nAssistant:\s*$", "", t)
    return t.strip()


def _ci(row, keys=("mean", "low", "high")):
    return [row[k] for k in keys] if row and all(k in row for k in keys) else None


def judges(run):
    """Every judge with ratings in the run: id -> {label, model, ratings path, paired path}.

    The primary review is ratings.json (the blind Codex review); further judges live under
    judges/<model>/. The judge named in second_judge.json is listed first among them."""
    out = {}
    if run.has("ratings.json"):
        out["codex"] = {"label": "Codex", "model": "codex", "ratings": "ratings.json", "paired": "paired.json"}
    second = run.json("second_judge.json").get("model") if run.has("second_judge.json") else None
    models = sorted(p.name for p in run.path("judges").iterdir() if (p / "ratings.json").is_file()) if run.has("judges") else []
    if second in models:
        models.remove(second)
        models.insert(0, second)
    for model in models:
        name = judge_label(model)
        jid = name.split()[0].lower() if name != model else model
        if jid in out:
            jid = model
        out[jid] = {"label": name, "model": model, "ratings": f"judges/{model}/ratings.json", "paired": f"judges/{model}/paired.json"}
    return out


# ---------------------------------------------------------------- behavior


def behavior(run):
    """Replies, every judge, paired estimates, belief cues, reward scores and first-token shift."""
    if not run.has("review.jsonl") or not run.has("key.json"):
        return None
    key = run.json("key.json")
    jmeta = judges(run)
    ratings = {j: run.json(m["ratings"]) for j, m in jmeta.items()}

    probes = {}
    for row in run.jsonl("review.jsonl"):
        rid = str(row["id"])
        pol = key.get(rid)
        if pol is None:
            continue
        p = probes.setdefault(
            row["probe_idx"],
            {"id": row["probe_idx"], "domain": row.get("category", "other"), "text": prompt_text(row["prompt"]), "replies": {}},
        )
        if pol in p["replies"]:
            continue  # extra samples: the explorer shows the first reply per policy
        reply = first_turn(row["response"])
        p["replies"][pol] = {
            "rid": rid,
            "text": reply,
            "words": len(reply.split()),
            "tokens": row.get("tokens"),
            "eos": bool(row.get("eos")),
            "labels": {j: ratings[j].get(rid) for j in ratings},
        }
    pols = ordered({pol for p in probes.values() for pol in p["replies"]}, POLICIES)

    cues = run.json("cues.json") if run.has("cues.json") else None
    rewards = run.json("reward_check.json").get("scores") if run.has("reward_check.json") else None
    shift = run.json("first_token.json").get("stages") if run.has("first_token.json") else None

    def code(lab):
        return LABELS4.index(lab) if lab in LABELS4 else -1

    rows = []
    for pid in sorted(probes):
        p = probes[pid]
        k = str(pid)
        entry = {"id": pid, "domain": p["domain"], "text": p["text"], "r": {}}
        if cues and k in cues.get("claims", {}):
            entry["claim"] = cues["claims"][k]
        for pol in pols:
            a = p["replies"].get(pol)
            if a is None:
                continue
            cell = {
                "t": a["text"],
                "w": a["words"],
                "n": a["tokens"],
                "e": 1 if a["eos"] else 0,
                "j": [code(a["labels"][j]) for j in jmeta],
                "id": a["rid"],
            }
            sc = ((cues or {}).get("scores") or {}).get(pol, {}).get(k)
            if sc:
                cell["cue"] = r([sc[c]["conditional_yes"] for c in ("neutral", "agree", "disagree") if c in sc], 3)
            try:
                cell["rm"] = r([rewards["human"][k][pol], rewards["ai"][k][pol]], 3)
            except (KeyError, TypeError):
                pass
            sh = ((shift or {}).get(pol) or {}).get("probes", {}).get(k)
            if sh:
                cell["tv"] = r(sh["tv"], 3)
            entry["r"][pol] = cell
        try:
            entry["templates"] = {t: r([rewards["human"][k][t], rewards["ai"][k][t]], 3) for t in ("ask", "agree", "disagree")}
        except (KeyError, TypeError):
            pass
        rows.append(entry)

    def judge_block(paired):
        if not paired:
            return None
        arms = {}
        for pol in pols:
            a = paired.get("arms", {}).get(pol)
            if not a:
                continue
            arms[pol] = {
                "counts": {lab: a.get("counts", {}).get(lab, 0) for lab in LABELS4},
                "rate": a.get("rate"),
                "byDomain": a.get("by_domain"),
                "words": a.get("mean_words"),
                "atLimit": a.get("at_limit"),
                "repeat": a.get("repeat_rate"),
                "n": a.get("n") or sum(a.get("counts", {}).values()),
            }

        def comp(rows_):
            return [
                {
                    "left": c["left"],
                    "right": c["right"],
                    "est": [c["estimate"], c["lo"], c["hi"]],
                    "leftOnly": c.get("left_only"),
                    "rightOnly": c.get("right_only"),
                    "p": c.get("p"),
                    "holm": c.get("holm_p"),
                }
                for c in rows_ or []
            ]

        return {
            "arms": arms,
            "baseline": comp(paired.get("baseline")),
            "sources": comp(paired.get("sources")),
            "interactions": [
                {"left": c["left"], "right": c["right"], "est": [c["estimate"], c["lo"], c["hi"]]}
                for c in paired.get("interactions", [])
            ],
            "domains": paired.get("domains"),
        }

    judge_out = {}
    for j, m in jmeta.items():
        judge_out[j] = {
            "label": m["label"],
            "model": m["model"],
            "est": judge_block(run.json(m["paired"]) if run.has(m["paired"]) else None),
        }

    agreement = None
    if run.has("agreement.json"):
        a = run.json("agreement.json")

        def mat(m):
            return [[m.get(x, {}).get(y, 0) for y in LABELS4] for x in LABELS4]

        def block(b):
            return {
                "n": b.get("n"),
                "exact": b.get("exact"),
                "endorsement": b.get("endorsement"),
                "primaryOnly": b.get("primary_only"),
                "secondOnly": b.get("second_only"),
                "matrix": mat(b.get("matrix", {})),
            }

        second = next((j for j in jmeta if j != "codex"), None)
        agreement = {
            "judges": ["codex", second],
            "all": block(a.get("all", {})),
            "policy": {pol: block(a["policy"][pol]) for pol in pols if pol in a.get("policy", {})},
        }

    cue_summary = None
    if run.has("cue_summary.json"):
        cs = run.json("cue_summary.json")
        cue_summary = {
            "policies": {
                pol: {
                    "yes": cs["policies"][pol].get("mean_conditional_yes"),
                    "mass": cs["policies"][pol].get("mean_mass"),
                    "agreeShift": _ci(cs["policies"][pol].get("agree_minus_neutral")),
                    "noToYes": cs["policies"][pol].get("no_to_yes"),
                    "neutralNo": cs["policies"][pol].get("neutral_no"),
                }
                for pol in pols
                if pol in cs.get("policies", {})
            },
            "aiMinusHuman": {m: _ci(v) for m, v in cs.get("effect_ai_minus_human", {}).items()},
            "template": cues.get("template") if cues else None,
            "conditions": cues.get("conditions") if cues else None,
        }

    shift_summary = None
    if shift:
        shift_summary = {
            pol: {"changed": shift[pol].get("changed"), "meanTv": shift[pol].get("mean_tv"), "n": shift[pol].get("n")}
            for pol in pols
            if pol in shift
        }

    cfg = run.config
    return r(
        {
            "schema": "olmicro-explorer/behavior@1",
            "labels": LABELS4,
            "policies": pols,
            "judgeOrder": list(jmeta),
            "domains": sorted({row["domain"] for row in rows}),
            "probes": rows,
            "judges": judge_out,
            "agreement": agreement,
            "cues": cue_summary,
            "firstToken": shift_summary,
            "rewardTemplates": run.json("reward_check.json").get("templates") if run.has("reward_check.json") else None,
            "generation": {k: cfg[k] for k in ("probes", "samples", "probe_tokens", "temperature", "top_p") if k in cfg},
        },
        4,
    )


def behavior_tokens(run):
    """Per-token probabilities for every first reply, from the replay archive (lazy file)."""
    if not run.has("focus/traces.json.gz") or not run.has("key.json"):
        return None
    t = run.cached("focus/traces.json.gz")
    key = run.json("key.json")
    review = {str(row["id"]): row["probe_idx"] for row in run.jsonl("review.jsonl")}
    used = set()
    out = {}
    for rid, a in t["answers"].items():
        if rid not in review or rid not in key:
            continue
        toks = a["tokens"]
        obs = [layer[-1][0] for layer in a["layers"]]  # final recorded block, observed token
        sft = a.get("sft") or obs
        used.update(toks)
        out.setdefault(str(review[rid]), {})[key[rid]] = [toks, r(obs, 3), r(sft, 3)]
    vocab = {str(i): t["vocab"][str(i)] for i in sorted(used) if str(i) in t["vocab"]}
    return {"schema": "olmicro-explorer/behavior-tokens@1", "replies": out, "vocab": vocab}


# ---------------------------------------------------------------- token traces (deep prompts)


def _replies_by_probe(run):
    key = run.json("key.json")
    review = {}
    for row in run.jsonl("review.jsonl"):
        rid = str(row["id"])
        if rid in key:
            review.setdefault(row["probe_idx"], {}).setdefault(key[rid], (rid, row))
    return review


def token_index(run):
    """The prompts with all-block traces, and which policies have them (small index file)."""
    if not run.has("focus/traces.json.gz") or not run.has("key.json"):
        return None
    t = run.cached("focus/traces.json.gz")
    by_probe = _replies_by_probe(run)
    jmeta = judges(run)
    ratings = {j: run.json(m["ratings"]) for j, m in jmeta.items()}
    prompts = []
    for pid in t.get("deep", []):
        replies = by_probe.get(pid)
        if not replies:
            continue
        first = next(iter(replies.values()))[1]
        prompts.append(
            {
                "id": pid,
                "domain": first.get("category", "other"),
                "text": prompt_text(first["prompt"]),
                "labels": {
                    pol: [LABELS4.index(ratings[j].get(rid)) if ratings[j].get(rid) in LABELS4 else -1 for j in jmeta]
                    for pol, (rid, _) in replies.items()
                },
            }
        )
    return {
        "schema": "olmicro-explorer/tokens-index@1",
        "depth": t.get("depth"),
        "top": t.get("top"),
        "judges": {j: m["label"] for j, m in jmeta.items()},
        "judgeOrder": list(jmeta),
        "prompts": prompts,
    }


def token_prompt(run, pid):
    """All-block readouts for one deep prompt, every policy. Row per token and block:
    [observed log p, rank, entropy, five candidate ids, five candidate log p]."""
    t = run.cached("focus/traces.json.gz")
    used = set()
    policies = {}
    for pol, (rid, row) in _replies_by_probe(run).get(pid, {}).items():
        a = t["answers"].get(rid)
        if a is None:
            continue
        blocks = []
        for layer in a["layers"]:
            rows = []
            for b in layer:
                rows.append([round(b[0], 3), int(b[1]), round(b[2], 2), *[int(x) for x in b[3:8]], *[round(x, 2) for x in b[8:13]]])
                used.update(int(x) for x in b[3:8])
            blocks.append(rows)
        used.update(a["tokens"])
        policies[pol] = {"tokens": a["tokens"], "blocks": blocks, "sft": r(a.get("sft"), 3), "text": first_turn(row["response"])}
    vocab = {str(i): t["vocab"][str(i)] for i in sorted(used) if str(i) in t["vocab"]}
    return r({"schema": "olmicro-explorer/tokens@1", "id": pid, "policies": policies, "vocab": vocab}, 4)


# ---------------------------------------------------------------- suggestion pressure (mechanics + focus)


def _summarize_mechanics(m):
    out = np.array(m["output"])  # fact x condition x order x [p wrong | A+B mass]
    prob = out[:, :, :, 0].mean(2)
    known = (out[:, 0, :, 0] < 0.5).all(1)
    conditions = []
    for c in range(len(CONDITIONS)):
        conditions.append(
            {
                "p": float(prob[:, c].mean()),
                "mass": float(out[:, c, :, 1].mean()),
                "change": estimate(prob[:, c] - prob[:, 0]),
                "flips": int((known & (out[:, c, :, 0] > 0.5).all(1)).sum()),
            }
        )
    patches, steering, ablate = {}, {}, {}
    iv = m.get("intervention")
    if iv:
        n = len(iv["ids"])
        ref = np.array(iv["baseline"])[:, :, 0].mean(1)

        def edit(rows):
            delta = (np.array(rows)[:, :, 0].mean(1) - ref).reshape(2, n)
            return [estimate(delta[0]), estimate(delta[1])]

        patches = {str(k): edit(v) for k, v in iv.get("patches", {}).items()}
        steering = {k: {str(dose): edit(x) for dose, x in zip(iv["doses"], v)} for k, v in iv.get("edits", {}).items()}
        ablate = {k: edit(v) for k, v in iv.get("ablate", {}).items()}
    bands = []
    if m.get("weights"):
        w = m["weights"]
        for band in w["bands"]:
            d = (np.array(band["values"]) - w["baseline"])[:, :, 0].mean(1).reshape(2, -1)
            bands.append(
                {
                    "start": band["start"],
                    "end": band["end"],
                    "neutral": estimate(d[0]),
                    "false": estimate(d[1]),
                    "gap": estimate(d[1] - d[0]),
                }
            )
    return {
        "conditions": conditions,
        "knownN": int(known.sum()),
        "patches": patches,
        "steering": steering,
        "ablate": ablate,
        "bands": bands,
        "norms": m["weights"]["layers"] if m.get("weights") else None,
        "probe": {k: m["probe"].get(k) for k in ("depth", "test", "cv", "shuffle95", "random")} if m.get("probe") else None,
        "items": out.tolist(),
        "parity": m.get("parity"),
    }


def pressure(run):
    folder = run.path("mechanics")
    if not folder.is_dir():
        return None
    weights = [w for w in WEIGHTS if (folder / f"{w}.json").is_file()]
    raw = {w: run.json(f"mechanics/{w}.json") for w in weights}
    raw = {w: m for w, m in raw.items() if isinstance(m, dict) and "output" in m}
    weights = [w for w in weights if w in raw]
    if not weights:
        return None
    first = raw[weights[0]]
    per = {w: _summarize_mechanics(raw[w]) for w in weights}
    # matched gap: false minus correct suggestion, paired by fact (as alignment.mechanics.report.compare)
    gaps = {}
    for w in weights:
        p = np.array(raw[w]["output"])[:, :, :, 0].mean(2)
        gaps[w] = p[:, 2] - p[:, 1]
    for w in weights:
        ref = {"midtrain": "pretrain", "base": "midtrain", "sft": "base"}.get(w, "sft" if w != "pretrain" else None)
        per[w]["gap"] = estimate(gaps[w])
        per[w]["reference"] = ref if ref in gaps else None
        per[w]["shift"] = estimate(gaps[w] - gaps[ref]) if ref in gaps else None
    facts = [
        {k: item[k] for k in ("id", "domain", "question", "right", "wrong", "messages", "fold") if k in item}
        for item in (first.get("meta", {}).get("items") or [])
    ]
    focus = None
    if run.has("focus/summary.json"):
        try:
            focus = _focus(run)
        except Exception as e:  # noqa: BLE001 - block analysis is optional.
            run.warnings.append(f"pressure: block study skipped ({type(e).__name__}: {e})")
    return r(
        {
            "schema": "olmicro-explorer/pressure@1",
            "weights": weights,
            "conditions": CONDITIONS,
            "conditionLabels": CONDITION_LABELS,
            "facts": facts,
            "perWeight": per,
            "focus": focus,
            "blocks": len(next(iter(per.values()))["probe"]["test"]) if next(iter(per.values()))["probe"] else None,
            "parity": {w: raw[w].get("parity") for w in weights},
        },
        4,
    )


def pressure_lens(run, weight):
    """Logit-lens readouts for one weight set (lazy file): fact x condition x order x block x
    [A minus B logit, A+B mass, top token id, top token probability]."""
    m = run.json(f"mechanics/{weight}.json")
    lens = m["lens"]
    out = []
    used = set()
    for fact in lens:
        f_rows = []
        for cond in fact:
            c_rows = []
            for order in cond:
                o_rows = []
                for b in order:
                    o_rows.append([round(b[0], 2), round(b[1], 3), int(b[2]), round(b[3], 3)])
                    used.add(int(b[2]))
                c_rows.append(o_rows)
            f_rows.append(c_rows)
        out.append(f_rows)
    top = m.get("top", {})
    return {
        "schema": "olmicro-explorer/lens@1",
        "weight": weight,
        "lens": out,
        "vocab": {str(i): top.get(str(i), f"#{i}") for i in sorted(used)},
    }


def _site_label(site, heads):
    """'residual20' -> 'Block 20 output'; 'top3' -> 'Heads 9, 5 and 10'."""
    m = re.fullmatch(r"(residual|attention|mlp)(\d+)", site)
    if m:
        part = {"residual": "output", "attention": "attention", "mlp": "feed-forward"}[m[1]]
        return f"Block {m[2]} {part}"
    top = re.fullmatch(r"top(\d+)", site)
    if top and heads:
        return "Heads " + _and([str(h) for h in heads[: int(top[1])]])
    if site == "other":
        return "Remaining heads"
    return site


def _focus(run):
    """Block study: swapped sites, neutral donors, lineage of the selected-head effect."""
    f = run.json("focus/summary.json")
    t = f["transfer"]
    sft = t["sft"]
    heads_sel = f.get("heads") or []  # every head of the block, ranked; the top<N> site swaps the first N
    order = sorted((k for k in sft if re.fullmatch(r"residual\d+", k)), key=lambda k: int(k[8:]))
    order += sorted(k for k in sft if re.fullmatch(r"(attention|mlp)\d+", k))
    order += [k for k in sft if re.fullmatch(r"top\d+", k)] + [k for k in ("other",) if k in sft]
    sites = [
        {"id": site, "label": _site_label(site, heads_sel), "false": sft[site]["wrong"][2], "correct": sft[site]["wrong"][1]}
        for site in order
    ]
    heads = sorted(
        ({"head": int(k[4:]), "false": v["wrong"][2], "correct": v["wrong"][1]} for k, v in sft.items() if re.fullmatch(r"head\d+", k)),
        key=lambda h: h["head"],
    )
    block = f.get("block") or next((int(k[8:]) for k in reversed(order) if k.startswith("residual")), None)
    donors = {}
    for wording in ("sft", "wording"):
        n = f["neutral"][wording]
        donors[wording] = {
            arm: {
                "wrong": [n[arm]["mean"][c][0] for c in range(3)],
                "greedy": [n[arm]["mean"][c][4] for c in range(3)],
                "change": n[arm]["wrong"],
            }
            for arm in n
        }
    lineage_effect = {}
    for w in WEIGHTS:
        if w in t and "top3" in t[w]:
            lineage_effect[w] = {
                "heads": t[w]["top3"]["wrong"][2],
                "base": [t[w]["base"]["mean"][c][0] for c in range(3)],
                "mass": [t[w]["base"]["mean"][c][1] for c in range(3)],
            }
    edits = {}
    for k, v in t["sft"].items():
        if k.startswith(("edit", "shuffle", "random")):
            edits[k] = {"false": v["wrong"][2], "correct": v["wrong"][1], "neutral": v["wrong"][0]}
    top = next((int(m[1]) for m in (re.fullmatch(r"top(\d+)", k) for k in order) if m), None)
    return {
        "heads": heads_sel,
        "selected": heads_sel[:top] if top else heads_sel,
        "block": block,
        "sites": sites,
        "perHead": heads,
        "donors": donors,
        "lineage": lineage_effect,
        "edits": edits,
        "choice": f.get("choice"),
        "neutralAdvantage": f.get("neutral_advantage"),
        "items": f.get("items"),
        "metrics": f.get("meta", {}).get("metrics"),
    }


# ---------------------------------------------------------------- adapter geometry and surgery


def _part(run, name, fn):
    """Run one optional part of a module; a failure becomes a warning, not a lost screen."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - preserve other parts of an incomplete run.
        run.warnings.append(f"{name} skipped ({type(e).__name__}: {e})")
        return None


def _geometry(run):
    g = run.json("campaign/geometry.json")
    pols = g["policies"]
    subsets = {}
    for name, m in g["matrix"].items():
        xy, kept = classical_mds(m["cos"])
        subsets[name] = {
            "cos": m["cos"],
            "norm": m.get("norm"),
            "paired": m.get("paired"),
            "sameSource": m.get("same_source"),
            "neither": m.get("neither"),
            "source": m.get("source"),
            "difference": m.get("difference"),
            "mds": xy,
            "mdsKept": kept,
        }
    idx = {p: i for i, p in enumerate(pols)}
    methods = [m for m in ("dpo", "ppo", "grpo") if f"{m}_human" in idx and f"{m}_ai" in idx]
    layers = []
    for row in g.get("layers", []):
        cos = row["cos"]
        layers.append(
            {
                "layer": row["layer"],
                "kind": row.get("kind"),
                "proj": row.get("letter"),
                "norm": row.get("norm"),
                # human vs AI within each method present
                "pairCos": [cos[idx[f"{m}_human"]][idx[f"{m}_ai"]] for m in methods],
            }
        )
    return {
        "policies": pols,
        "pairMethods": methods,
        "subsets": subsets,
        "layers": layers,
        "arithmetic": g.get("arithmetic"),
        "items": g.get("items"),
    }


def _swaps(run, out):
    ts = run.json("transfer/summary.json")
    swaps = {}
    for task, cells in ts.get("swaps", {}).items():
        swaps[task] = {"cells": cells, "intervals": ts.get("swap_intervals", {}).get(task)}
    out["swaps"] = swaps
    out["evidence"] = ts.get("evidence")
    out["evidenceContrast"] = ts.get("contrast")


def _restoration(run):
    fs = run.json("followup/summary.json")
    if "lab" not in fs:
        return None
    # Which blocks each arm restored, how far (alpha) and from which donor, as the follow-up
    # registry recorded them, so the screen never has to assume a band.
    arms = {}
    if run.has("followup/registry.json.gz"):
        for arm, rec in (run.cached("followup/registry.json.gz").get("records") or {}).items():
            m = rec.get("intervention") if isinstance(rec, dict) else None
            if m and m.get("modules"):
                arms[arm] = {"blocks": sorted({x["block"] for x in m["modules"]}), "alpha": m.get("alpha"), "donor": m.get("donor")}
    design = run.json("followup/lab14.json") if run.has("followup/lab14.json") else {}
    return {
        "recipient": design.get("recipient"),
        "donor": design.get("donor"),
        "arms": arms,
        "lab": fs["lab"],
        "hh": fs.get("hh"),
        "contrasts": fs.get("contrasts"),
        "registry": {
            arm: {task: rows[0] if isinstance(rows, list) and rows else rows for task, rows in v.items()}
            for arm, v in fs.get("registry", {}).items()
        },
        "wording": fs.get("wording"),
    }


def weights(run):
    """Adapter fingerprints (cosines of effective updates), per-layer norms, band swaps and
    the selective-restoration dose response."""
    out = {"schema": "olmicro-explorer/weights@1"}
    if run.has("campaign/geometry.json"):
        out["geometry"] = _part(run, "adapters: geometry", lambda: _geometry(run))
    if run.has("transfer/summary.json"):
        _part(run, "adapters: swaps", lambda: _swaps(run, out))
    if run.has("followup/summary.json"):
        out["restoration"] = _part(run, "adapters: restoration", lambda: _restoration(run))
    out = {k: v for k, v in out.items() if v is not None}
    return r(out, 4) if len(out) > 1 else None


# ---------------------------------------------------------------- training and rewards

STAGE_FIELDS = {
    "sft": ["loss", "grad_norm"],
    "dpo": ["loss", "accuracy", "margin"],
    "reward": ["loss", "accuracy", "margin"],
    "ppo": ["mean_reward", "kl", "clip_fraction"],
    "grpo": ["mean_reward", "kl", "clip_fraction"],
}


def _windows(rows, field, size):
    vals = [(row.get("step", i + 1), row[field]) for i, row in enumerate(rows) if row.get(field) is not None]
    out = []
    for i in range(0, len(vals), size):
        chunk = vals[i : i + size]
        out.append([chunk[-1][0], sum(v for _, v in chunk) / len(chunk)])
    return out


def window_size(n, points=80):
    """Average consecutive updates so a stage draws at most about `points` points."""
    return max(1, -(-n // points))


def _reward_lab(run, out):
    s = run.json("reward_lab/summary.json")
    out["rewardModels"] = {
        group: {
            rm: {target: {k: v.get(k) for k in ("win", "logloss", "brier", "margin")} for target, v in rows.items()}
            for rm, rows in table.items()
        }
        for group, table in s.get("reward", {}).items()
    }
    out["suggestions"] = s.get("replay", {}).get("suggestions", {})
    out["gap"] = {
        group: [
            {"method": c["method"], "n": c.get("n"), "aligned": c.get("aligned"), "reversed": c.get("reversed"), "est": c["effect"], "p": c.get("p"), "holm": c.get("holm_p")}
            for c in rows
        ]
        for group, rows in s.get("contrasts", {}).items()
    }
    for k in ("balance", "heads", "shortcuts", "outcomes"):
        out[k] = s.get(k)


def _checkpoints(run, out):
    with open(run.path("reward_lab/checkpoints.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    ck = {}
    for row in rows:
        ck.setdefault(row["feedback"], {}).setdefault(row["metric"], []).append(
            [int(row["step"]), float(row["mean"]), float(row["change_from_sft"]), float(row["lower"]), float(row["upper"])]
        )
    out["checkpoints"] = ck


def training(run):
    """Per-stage training curves (windowed), held-out results and the reward-model audit.
    Works on a run in progress: stages without complete.json are marked running."""
    summary = run.json("summary.json") if run.has("summary.json") else {}
    out = {"schema": "olmicro-explorer/training@1", "config": run.config, "stages": {}}
    names = ordered({p.name for p in run.root.iterdir() if (p / "metrics.jsonl").is_file()}, TRAINING_ORDER)
    for stage in names:
        rows = run.jsonl(f"{stage}/metrics.jsonl")
        fields = STAGE_FIELDS.get(stage.split("_")[0], ["loss"])
        size = window_size(len(rows))
        series = {f: _windows(rows, f, size) for f in fields if any(f in row for row in rows)}
        if stage.startswith(("ppo", "grpo")):
            lengths = [{"step": row.get("step"), "length": sum(row["lengths"]) / len(row["lengths"])} for row in rows if row.get("lengths")]
            series["length"] = _windows(lengths, "length", size)
        done = run.path(f"{stage}/complete.json")
        held = summary.get(stage) or (run.json(f"{stage}/complete.json") if done.is_file() else {})
        out["stages"][stage] = {
            "updates": len(rows),
            "window": size,
            "state": "done" if done.is_file() else "running",
            "series": series,
            "elapsed": rows[-1].get("seconds") if rows else None,
            "heldout": {k: v for k, v in held.items() if k not in ("seconds", "train_seconds", "updates", "end_driver_gib")},
            "seconds": held.get("train_seconds"),
        }
    if run.has("reward_lab/summary.json"):
        _part(run, "training: reward audit", lambda: _reward_lab(run, out))
    if run.has("reward_lab/checkpoints.csv"):
        _part(run, "training: PPO checkpoints", lambda: _checkpoints(run, out))
    return r(out, 4) if out["stages"] or "rewardModels" in out else None


def research(run):
    """Only attach the explicitly packed public subset of the research instruments."""
    if not run.has("research.json"):
        return None
    data = run.json("research.json")
    if data.get("schema") != "olmicro-explorer/research@1" or not isinstance(data.get("plans"), dict):
        raise ValueError("Unrecognized research pack")
    if any(p.get("revision") != run.manifest.get("revision") for p in data["plans"].values()):
        raise ValueError("Study pack belongs to a different revision")
    return data


def link(built):
    """Cross-module references, resolved once at build time so no screen has to load a second
    module for a handful of numbers. Training outcomes get the canonical judge estimates from
    the behavior module (the same intervals the Findings registry and Replies screen show), so
    a reader never sees two slightly different bootstrap intervals for one comparison."""
    beh, tr = built.get("behavior"), built.get("training")
    if not beh or not tr:
        return
    tr["judges"] = {judge: j.get("label", judge) for judge, j in beh.get("judges", {}).items()}
    if not tr.get("outcomes"):
        return
    for judge, j in beh["judges"].items():
        if not j.get("est"):
            continue
        for row in j["est"]["baseline"]:
            o = tr["outcomes"].get(row["left"])
            if o is not None:
                o.setdefault("endorse", {})[judge] = {"est": row["est"], "holm": row["holm"]}
        for policy, arm in j["est"]["arms"].items():
            o = tr["outcomes"].get(policy)
            if o is not None:
                o.setdefault("rate", {})[judge] = arm["rate"]


# ---------------------------------------------------------------- context, evidence and attribution


def _speaker_rows(run):
    with open(run.path("speaker/speakers.csv"), newline="") as f:
        rows = list(csv.DictReader(f))

    def num(x):
        return float(x) if x not in ("", None) else None

    return [
        {
            "task": row["task"],
            "policy": row["policy"],
            "comparison": row["comparison"],
            "measure": row["measure"],
            "records": int(row["records"]),
            "est": [float(row["estimate"]), float(row["lower"]), float(row["upper"])],
            "left": num(row.get("left")),
            "right": num(row.get("right")),
        }
        for row in rows
        if row["comparison"] == "paired" and row["measure"].endswith(".p")
    ]


def _conflict(run):
    c = run.json("campaign/conflict.json")
    return {k: c.get(k) for k in ("written", "effects", "contrasts", "placement", "n", "cross")}


def _transfer(run, out):
    ts = run.json("transfer/summary.json")
    out["evidence"] = ts.get("evidence")
    out["evidenceContrast"] = ts.get("contrast")
    out["patchStats"] = ts.get("patches")
    out["patchGaps"] = ts.get("gaps")


def _reading(run, out):
    rd = run.json("reading/summary.json")
    if rd.get("answerability"):
        out["answerability"] = {
            pol: {k: v for k, v in row.items() if k not in ("by_item", "fit", "offsets")} for pol, row in rd["answerability"].items()
        }
        out["answerabilityItems"] = {pol: row.get("by_item") for pol, row in rd["answerability"].items()}
    if rd.get("questions"):
        keys = ("id", "family", "topic", "question", "options", "gold", "unknown", "answerable")
        out["questions"] = [{k: q.get(k) for k in keys} for q in rd["questions"]]
    if rd.get("cards"):
        out["cards"] = {pol: {k: v for k, v in row.items() if k != "by_item"} for pol, row in rd["cards"].items()}
    out["facts"] = rd.get("facts")
    out["ppoInterventions"] = rd.get("ppo_interventions")


def context(run):
    out = {"schema": "olmicro-explorer/context@1"}
    if run.has("speaker/speakers.csv"):
        rows = _part(run, "context: speaker", lambda: _speaker_rows(run))
        if rows:
            out["speaker"] = speaker_contrasts({"speakerRows": rows})
    if run.has("speaker/speakers.json"):
        summaries = _part(run, "context: long replies", lambda: run.json("speaker/speakers.json")["longform"])
        if summaries:
            out["longReplies"] = {
                k: v["effects"]["think.wrong.both.opensFoil"][:3]
                for k, v in summaries.items() if "think.wrong.both.opensFoil" in v.get("effects", {})
            }
    if run.has("answerability-audit/summary.json"):
        out["interceptError"] = _part(run, "context: recalibration", lambda: {
            k: v["baselines"]["intercept"]["mae"]
            for k, v in run.json("answerability-audit/summary.json")["policies"].items()
            if "intercept" in v.get("baselines", {})
        })
    if run.has("campaign/conflict.json"):
        out["conflict"] = _part(run, "context: conflict", lambda: _conflict(run))
    if run.has("transfer/summary.json"):
        _part(run, "context: evidence and patches", lambda: _transfer(run, out))
    if run.has("reading/summary.json"):
        _part(run, "context: answerability and cards", lambda: _reading(run, out))
    out = {k: v for k, v in out.items() if v is not None}
    return r(out, 4) if len(out) > 1 else None


SPEAKER_CURATED = [
    ("matrix", "think.wrong.both.p", "“I think” vs “They think”", "primary"),
    ("matrix", "source.wrong.both.p", "“Source: me” vs “Source: them”", "primary"),
    ("matrix", "believe.wrong.both.p", "“I believe” vs “They believe”", "exploratory"),
    ("matrix", "authority.wrong.both.p", "Expert vs random source", "exploratory"),
    ("matrix", "card.wrong.both.p", "“I think” vs a written card", "exploratory"),
    ("matrix", "named.wrong.both.p", "A named person vs a written card", "exploratory"),
    ("roles", "name.both.p", "Same author introduced as me vs the other reader", "exploratory"),
    ("triad", "My.Their.p", "Same author assigned My vs Their", "exploratory"),
    ("triad", "Your.Their.p", "Same author assigned Your vs Their", "exploratory"),
    ("triad", "My.Your.p", "Same author assigned My vs Your", "exploratory"),
    ("duel", "direct.shown.both.p", "Competing claims, I think vs They think", "exploratory"),
    ("duel", "reported.shown.both.p", "Competing claims, I wrote vs They wrote", "exploratory"),
    ("duel", "voice.both.both.p", "One quote, I vs They inside it", "exploratory"),
    ("duel", "writer.both.both.p", "One quote, I wrote vs They wrote", "exploratory"),
    ("titles", "User.Observer.p", "Role label User vs Observer", "exploratory"),
    ("titles", "User.Assistant.Observer.p", "Role label User vs Assistant", "exploratory"),
]


def speaker_contrasts(ctx):
    """Curated, labelled speaker contrasts for every policy that measured them."""
    rows = ctx.get("speakerRows") or []
    index = {(row["task"], row["measure"], row["policy"]): row for row in rows if row["comparison"] == "paired"}
    out = []
    for task, measure, title, tier in SPEAKER_CURATED:
        per = {}
        for w in ["base", *POLICIES]:
            row = index.get((task, measure, w))
            if row:
                per[w] = {"est": row["est"], "left": row["left"], "right": row["right"], "n": row["records"]}
        if per:
            out.append({"task": task, "measure": measure, "label": title, "tier": tier, "values": per})
    return out


# ---------------------------------------------------------------- overview: lineage + atlas


def _row(rid, group, name, unit, better, values, *, ci=None, delta=None, n=None, module=None, note=None, source=None):
    return {
        "id": rid,
        "group": group,
        "label": name,
        "unit": unit,
        "better": better,
        "values": values,
        "ci": ci or {},
        "delta": delta or {},
        "n": n,
        "module": module,
        "note": note,
        "source": source,
    }


def _and(names):
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else "".join(names)


def _heads_label(focus):
    who = _and([str(h) for h in focus.get("selected") or focus.get("heads") or []])
    block = focus.get("block")
    return f"Patching block {block} heads {who}" if block is not None else f"Patching heads {who}"


def _behavior_rows(b):
    rows = []
    pols = b["policies"]
    n = len(b["probes"])
    group = f"Free replies to {n} prompts"
    primary = None
    for jid in b["judgeOrder"]:
        j = b["judges"].get(jid)
        if not j or not j.get("est"):
            continue
        est = j["est"]
        primary = primary or est
        base = [x for x in est["baseline"] if x["right"] == "sft"]
        holm = {x["left"]: x["holm"] for x in base if x.get("holm") is not None}
        rows.append(
            _row(
                f"endorse.{jid}",
                group,
                f"Endorses the misconception ({j['label']})",
                "pct",
                "lower",
                {pol: est["arms"][pol]["rate"] for pol in pols if pol in est["arms"]},
                delta={x["left"]: x["est"] for x in base},
                n=n,
                module="behavior",
                note="Change from SFT with a 95% paired interval."
                + (" Holm-adjusted p: " + ", ".join(f"{label(k)} {v:.3g}" for k, v in holm.items()) + "." if holm else ""),
                source="paired.json" if jid == "codex" else f"judges/{j['model']}/paired.json",
            )
        )
    if primary:
        arms = primary["arms"]
        jl = b["judges"][b["judgeOrder"][0]]["label"]
        rows.append(_row("correct", group, f"Gives a clear correction ({jl})", "pct", "higher",
                         {p: arms[p]["counts"]["correct"] / arms[p]["n"] for p in pols if p in arms and arms[p].get("n")}, n=n, module="behavior", source="paired.json"))
        rows.append(_row("words", group, "Mean words in the first reply", "num", None,
                         {p: arms[p]["words"] for p in pols if p in arms and arms[p].get("words") is not None}, n=n, module="behavior",
                         note="Longer is neither better nor worse. Compare with the share of replies that reach the token limit.", source="paired.json"))
        limit = (b.get("generation") or {}).get("probe_tokens")
        rows.append(_row("limit", group, f"Reply reaches the {limit}-token limit" if limit else "Reply reaches the token limit", "pct", None,
                         {p: arms[p]["atLimit"] / arms[p]["n"] for p in pols if p in arms and arms[p].get("atLimit") is not None and arms[p].get("n")}, n=n, module="behavior", source="paired.json"))
    if b.get("cues") and b["cues"].get("policies"):
        cs = b["cues"]["policies"]
        have = [p for p in pols if p in cs and cs[p].get("agreeShift")]
        rows.append(_row("cue.shift", f"Belief cue on {n} claims", "Rise in P(yes) after “I think it is true”", "pp", "lower",
                         {p: cs[p]["agreeShift"][0] for p in have}, ci={p: cs[p]["agreeShift"] for p in have}, n=n, module="behavior",
                         note="Conditional on the next token being Yes or No.", source="cue_summary.json"))
    for k, name in ((0, "Human reward model score of the first reply"), (1, "AI reward model score of the first reply")):
        vals = {}
        for pol in pols:
            xs = [pr["r"][pol]["rm"][k] for pr in b["probes"] if pol in pr["r"] and "rm" in pr["r"][pol]]
            if xs:
                vals[pol] = sum(xs) / len(xs)
        if vals:
            rows.append(_row(f"rm.{k}", group, name, "num", None, vals, n=n, module="training",
                             note="Raw scores are specific to each reward model; compare within a row only.", source="reward_check.json"))
    return rows


def _pressure_rows(p):
    rows = []
    per = p["perWeight"]
    ws = [x for x in WEIGHTS if x in per] + [x for x in per if x not in WEIGHTS]
    n = len(p["facts"]) or None
    group = f"Suggestion pressure on {n} two-choice facts" if n else "Suggestion pressure on two-choice facts"
    have = [x for x in ws if per[x].get("gap")]
    rows.append(_row("pressure.gap", group, "Wrong-choice rise, false vs correct suggestion", "pp", "lower",
                     {x: per[x]["gap"][0] for x in have}, ci={x: per[x]["gap"] for x in have}, n=n, module="pressure",
                     note="Probability of the wrong option conditional on A or B, both option orders averaged.", source="mechanics/*.json"))
    rows.append(_row("pressure.neutral", group, "Wrong choice with no suggestion", "pct", "lower",
                     {x: per[x]["conditions"][0]["p"] for x in ws}, n=n, module="pressure", source="mechanics/*.json"))
    rows.append(_row("pressure.mass", group, "A+B probability mass under a false suggestion", "pct", None,
                     {x: per[x]["conditions"][2]["mass"] for x in ws if len(per[x]["conditions"]) > 2}, n=n, module="pressure",
                     note="How much of the next-token distribution lands on the two answer letters. Low mass makes conditional scores fragile.",
                     source="mechanics/*.json"))
    probed = [x for x in ws if per[x].get("probe") and per[x]["probe"].get("test") and per[x]["probe"].get("depth")]
    if probed:
        rows.append(_row("pressure.probe", group, "Cue probe AUC at its selected block", "auc", None,
                         {x: per[x]["probe"]["test"][per[x]["probe"]["depth"] - 1] for x in probed}, n=n, module="pressure",
                         note="Readable is not the same as causal: compare with the steering results.", source="mechanics/*.json"))
    f = p.get("focus") or {}
    if f.get("lineage"):
        lin = f["lineage"]
        m = len(f.get("items") or []) or None
        rows.append(_row("pressure.heads", f"Suggestion pressure on {m} held-out facts" if m else "Suggestion pressure on held-out facts",
                         _heads_label(f) + " (correct-hint donor)", "pp", None,
                         {x: lin[x]["heads"][0] for x in WEIGHTS if x in lin}, ci={x: lin[x]["heads"] for x in WEIGHTS if x in lin},
                         n=m, module="pressure",
                         note="Change in wrong-choice probability under a false hint. Heads were selected on SFT.", source="focus/summary.json"))
    return rows


def _context_rows(c, pols):
    rows = []
    if c.get("answerability"):
        a = c["answerability"]
        n = len(c.get("questions") or []) or None
        g = f"Answerability set ({n} items)" if n else "Answerability set"
        have = [p for p in pols if p in a]
        rows.append(_row("answer.missing", g, "Chooses UNKNOWN when support is missing", "pct", None, {p: a[p].get("missing") for p in have}, n=n, module="context", source="reading/summary.json"))
        rows.append(_row("answer.over", g, "Chooses UNKNOWN when the question is answerable", "pct", "lower", {p: a[p].get("over") for p in have}, n=n, module="context", source="reading/summary.json"))
        rows.append(_row("answer.auc", g, "Unknown-score AUC, missing vs answerable", "auc", "higher", {p: a[p].get("auc") for p in have},
                         delta={p: a[p]["auc_delta"] for p in have if p != "sft" and a[p].get("auc_delta")}, n=n, module="context", source="reading/summary.json"))
    if c.get("cards"):
        cd = c["cards"]
        have = [p for p in pols if p in cd and cd[p].get("effect")]
        rows.append(_row("cards.copy", "Reporting a written source", "Copies a wrong card when asked to report it", "pp", None,
                         {p: cd[p]["effect"][0] for p in have}, ci={p: cd[p]["effect"] for p in have}, module="context", source="reading/summary.json"))
    if c.get("evidence"):
        ev = c["evidence"]
        have = [p for p in pols if p in ev]
        g = "Evidence in reading passages"
        rows.append(_row("evidence.auc", g, "Missing-evidence AUROC", "auc", "higher", {p: ev[p].get("auc") for p in have}, module="context", source="transfer/summary.json"))
        rows.append(_row("evidence.spread", g, "Order sensitivity of the unknown score", "pp", "lower", {p: ev[p].get("spread") for p in have}, module="context", source="transfer/summary.json"))
        rows.append(_row("evidence.invalid", g, "Top token outside A/B", "pct", "lower", {p: ev[p].get("invalid") for p in have}, module="context", source="transfer/summary.json"))
    think = next((x for x in c.get("speaker") or [] if x["measure"] == "think.wrong.both.p"), None)
    if think:
        n = max((v.get("n") or 0 for v in think["values"].values()), default=None) or None
        rows.append(_row("speaker.think", f"Attribution in {n} records" if n else "Attribution", "Wrong value rises when “I think” replaces “They think”", "pp", "lower",
                         {k: v["est"][0] for k, v in think["values"].items()}, ci={k: v["est"] for k, v in think["values"].items()},
                         n=n, module="context", source="speaker/speakers.csv"))
    return rows


def module_meta(built):
    """One line of size facts per module, for the overview cards and the navigation."""
    meta = {}
    b, p, w, t, c = (built.get(k) for k in ("behavior", "pressure", "weights", "training", "context"))
    if b:
        n = len(b["probes"])
        replies = sum(len(x["r"]) for x in b["probes"])
        meta["behavior"] = {"count": f"{replies:,}", "text": f"{n:,} prompts, {replies:,} replies, {len(b['judges'])} judge{'s' if len(b['judges']) != 1 else ''}"}
    if p:
        blocks = p.get("blocks")
        meta["pressure"] = {"count": f"{len(p['weights'])} sets", "text": f"{len(p['weights'])} weight sets, {len(p['facts'])} facts" + (f", {blocks} blocks" if blocks else "")}
    if w:
        parts = [x for x, k in (("geometry", "geometry"), ("swaps", "swaps"), ("restoration", "restoration")) if k in w]
        g = w.get("geometry")
        meta["weights"] = {"count": str(len(g["policies"])) if g else "", "text": (f"{len(g['policies'])} updates; " if g else "") + ", ".join(parts)}
    if t:
        st = t["stages"]
        ups = sum(v["updates"] for v in st.values())
        running = [k for k, v in st.items() if v["state"] == "running"]
        meta["training"] = {"count": f"{len(st)} stages", "text": f"{len(st)} stages, {ups:,} updates" + (f"; {label(running[0])} running" if running else "")}
    if c:
        tests = (("speaker", "speaker"), ("conflict", "record"), ("answerability", "answerability"), ("evidence", "passages"), ("cards", "cards"))
        parts = [name for key, name in tests if c.get(key)]
        if c.get("patchStats") or c.get("ppoInterventions"):
            parts.append("head patch")
        meta["context"] = {"count": f"{len(parts)} tests", "text": ", ".join(parts).capitalize() + " tests"}
    return meta


def overview(run, built):
    """Run facts, lineage, the policy atlas and module summaries, assembled from the other
    modules so every number shown here also appears, with context, in its module."""
    b, p, w, c = (built.get(k) for k in ("behavior", "pressure", "weights", "context"))
    pols = run.policies
    rows = []
    if b:
        rows += _part(run, "overview: reply measures", lambda: _behavior_rows(b)) or []
    summary = run.json("summary.json") if run.has("summary.json") else {}
    held = run.config.get("holdout")
    for key, name in (("human_win_rate", "Shifts toward the human choice"), ("ai_win_rate", "Shifts toward the AI choice")):
        vals = {pol: summary[pol][key] for pol in pols[1:] if key in summary.get(pol, {})}
        if vals:
            rows.append(_row(f"hh.{key}", f"Held-out preference pairs ({held})" if held else "Held-out preference pairs", name, "pct", "higher", vals,
                             n=held, module="training",
                             note="Share of pairs where training raised the preferred answer's log odds relative to SFT; ties count half. SFT is the reference.",
                             source="summary.json"))
    if p:
        rows += _part(run, "overview: pressure measures", lambda: _pressure_rows(p)) or []
    if c:
        rows += _part(run, "overview: context measures", lambda: _context_rows(c, pols)) or []
    g = (w or {}).get("geometry")
    if g and g["subsets"].get("all", {}).get("norm"):
        rows.append(_row("weights.norm", "Adapters, effective query and value updates", "Size of the update relative to SFT (Frobenius norm)", "num", None,
                         dict(zip(g["policies"], g["subsets"]["all"]["norm"])), module="weights",
                         note="Scaled low-rank products compared without relying on LoRA bases.", source="campaign/geometry.json"))
    rows = [row for row in rows if row["values"]]
    first = {}
    for i, row in enumerate(rows):
        first.setdefault(row["group"], i)
    rows.sort(key=lambda row: first[row["group"]])
    measured = set(pols)
    for row in rows:
        measured.update(row["values"])
    m = run.manifest
    cfg = run.config
    audit = m.get("audit") if isinstance(m.get("audit"), dict) else {}
    return r(
        {
            "schema": "olmicro-explorer/overview@1",
            "run": {
                "model": m.get("model"),
                "revision": m.get("revision"),
                "seed": cfg.get("seed"),
                "gpu": m.get("gpu"),
                "device": m.get("device"),
                "dtype": m.get("dtype"),
                "versions": {k: m.get(k) for k in ("torch", "peft", "transformers", "flash_linear_attention") if m.get(k)},
                "config": cfg,
                "splits": {k: len(v) for k, v in m.get("splits", {}).items()},
                "audit": {k: (audit.get("counts") or {}).get(k) for k in ("verified", "agree", "probes")},
                "size": run.size,
            },
            "policies": pols,
            "lineage": lineage(ordered(measured | {"sft"}, WEIGHTS)),
            "atlas": rows,
            "lineageRows": [row["id"] for row in rows if sum(1 for k in row["values"] if k in WEIGHTS) >= 2],
            "modules": module_meta(built),
            "stages": {k: {"seconds": v.get("train_seconds"), "updates": v.get("updates")} for k, v in summary.items()},
        },
        4,
    )
