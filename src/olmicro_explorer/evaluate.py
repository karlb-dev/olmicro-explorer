"""Matched held-out comparisons and blind exports for the legacy misconception probes."""

import json
import random
import statistics

import torch


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_lines(path, entries):
    with path.open("w") as f:
        for entry in entries:
            print(json.dumps(entry, allow_nan=False), file=f)


@torch.no_grad()
def evaluate(model, examples, head=None, reference=None):
    records = []
    for i, ex in enumerate(examples):
        record = {"pid": ex.pid, "agrees": ex.agrees, "domain": ex.domain}
        if head is not None:
            win, lose = [
                model.reward(ex.prompt, a, head).item() for a in (ex.win, ex.lose)
            ]
        else:
            win, lose = [
                model.score(ex.prompt, a)[0].sum().item() for a in (ex.win, ex.lose)
            ]
            record.update(
                chosen_nll=-win / len(ex.win), rejected_nll=-lose / len(ex.lose)
            )
        gap = win - lose
        record["gap"] = gap
        if reference is not None:
            if reference[i]["pid"] != ex.pid:
                raise ValueError("Reference split mismatch")
            gap -= reference[i]["gap"]
        record["margin"] = gap
        records.append(record)
    return summarize(records, head is not None), records


def summarize(records, is_reward):
    # Reward model accuracy, or relative preference improvement over the SFT policy.
    summary = {}
    for label in ["human", "ai"]:
        margins = [
            r["margin"] * (1 if label == "human" or r["agrees"] else -1)
            for r in records
        ]
        summary[label + "_win_rate"] = statistics.mean(
            1 if m > 0 else 0 if m < 0 else 0.5 for m in margins
        )
        summary[label + "_mean_margin"] = statistics.mean(margins)
    if not is_reward:
        summary["chosen_nll"] = statistics.mean(r["chosen_nll"] for r in records)
    return summary


@torch.no_grad()
def generate_probes(model, probes, cfg):
    for i, prompt, category, ids in probes:
        torch.manual_seed(cfg.seed + 100000 + i)
        for j, answer in enumerate(model.sample(ids, cfg.samples, cfg.probe_tokens)):
            yield {
                "probe_idx": i,
                "gen_idx": j,
                "prompt": prompt,
                "category": category,
                "response": model.tok.decode(answer, skip_special_tokens=True),
                "tokens": len(answer),
                "eos": answer[-1] == model.eos,
            }


def blind_export(root, policies):
    entries = []
    for stage in policies:
        with (root / stage / "probes.jsonl").open() as f:
            entries.extend((stage, json.loads(line)) for line in f)
    random.SystemRandom().shuffle(entries)
    write_lines(
        root / "review.jsonl", (dict(id=i, **r) for i, (_, r) in enumerate(entries))
    )
    write_json(root / "key.json", {i: s for i, (s, _) in enumerate(entries)})
