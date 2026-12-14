"""Measure all adapters on identical held-out pairs and misconception probes."""

import json
from time import monotonic

import torch

from ..models import scoring
from ..reports.build import report
from ..training.matched import length
from ..training.stages import reload
from .probes import blind_export, summarize, write_json, write_lines

POLICIES = (
    "sft",
    "dpo_human",
    "dpo_ai",
    "ppo_human",
    "ppo_ai",
    "grpo_human",
    "grpo_ai",
)
STAGES = POLICIES[:3] + ("reward_human", "reward_ai") + POLICIES[3:]


def read_json(path):
    return json.loads(path.read_text())


@torch.no_grad()
def heldout(model, examples, head, cfg, reference):
    scores = {}
    for group in scoring.batches(examples, cfg.batch, length):
        pairs = scoring.comparisons(group)
        values = (
            scoring.rewards(model, pairs, head)
            if head is not None
            else scoring.sequence_logps(model, pairs)
        )
        for ex, (win, lose) in zip(group, values.view(-1, 2).tolist(), strict=True):
            gap = win - lose
            r = {
                "pid": ex.pid,
                "agrees": ex.agrees,
                "domain": ex.domain,
                "gap": gap,
                "margin": gap
                if head is not None or reference is None
                else gap - reference[ex.pid],
            }
            if head is None:
                r.update(
                    chosen_nll=-win / len(ex.win), rejected_nll=-lose / len(ex.lose)
                )
            scores[ex.pid] = r
    return [scores[x.pid] for x in examples]


@torch.no_grad()
def generate(model, probes, cfg):
    for k, group in enumerate(
        scoring.batches(probes, cfg.probe_batch, lambda x: len(x[3]))
    ):
        torch.manual_seed(cfg.seed + 100000 + k)
        samples = scoring.sample(
            model,
            [p[3] for p in group],
            cfg.samples,
            cfg.probe_tokens,
            cfg.temperature,
            cfg.top_p,
        )
        for n, answer in enumerate(samples):
            i, prompt, category, _ = group[n // cfg.samples]
            yield {
                "probe_idx": i,
                "gen_idx": n % cfg.samples,
                "prompt": prompt,
                "category": category,
                "response": model.tok.decode(answer, skip_special_tokens=True),
                "tokens": len(answer),
                "eos": answer[-1] == model.eos,
            }


@torch.no_grad()
def first_tokens(model, probes, cfg, reference):
    output = {}
    for group in scoring.batches(probes, cfg.probe_batch, lambda x: len(x[3])):
        prompts = [p[3] for p in group]
        hidden = scoring.select(model, prompts, [[len(p) - 1] for p in prompts])
        logits = model.base.get_output_embeddings()(hidden).float()
        logits.index_fill_(-1, model.invalid, -torch.inf)
        probabilities = logits.softmax(-1).cpu()
        for (i, _, _, _), prob in zip(group, probabilities, strict=True):
            ref = reference.setdefault(i, prob)
            best = prob.argmax().item()
            top = [best] + [j for j in prob.topk(5).indices.tolist() if j != best][:4]
            output[i] = {
                "tv": (prob - ref).abs().sum().item() / 2,
                "changed": best != ref.argmax().item(),
                "top": [
                    {
                        "token": model.tok.decode([j]),
                        "p": prob[j].item(),
                        "baseline": ref[j].item(),
                    }
                    for j in top
                ],
            }
    return {
        "n": len(output),
        "changed": sum(s["changed"] for s in output.values()),
        "mean_tv": sum(s["tv"] for s in output.values()) / len(output),
        "probes": output,
    }


def review(root, model, examples, probes, cfg, ready_only=False):
    reference = None
    first_ref = {}
    summary = {}
    shift = {}
    for stage in STAGES:
        path = root / stage
        if ready_only and not (path / "trained.json").exists():
            continue
        print("Evaluating", stage, flush=True)
        start = monotonic()
        head = None if stage in POLICIES else model.head()
        reload(model, path, head)
        if head is None:
            if stage == "sft" or not (path / "first.json").exists():
                write_json(
                    path / "first.json", first_tokens(model, probes, cfg, first_ref)
                )
            shift[stage] = read_json(path / "first.json")
        if not (path / "complete.json").exists():
            stats = read_json(path / "trained.json")
            rows = heldout(model, examples, head, cfg, reference)
            write_lines(path / "heldout.jsonl", rows)
            stats.update(summarize(rows, head is not None))
            if head is None:
                write_lines(path / "probes.jsonl", generate(model, probes, cfg))
            stats["seconds"] = stats["train_seconds"] + monotonic() - start
            write_json(path / "complete.json", stats)
        summary[stage] = read_json(path / "complete.json")
        if stage == "sft":
            with (path / "heldout.jsonl").open() as f:
                reference = {r["pid"]: r["gap"] for r in map(json.loads, f)}
        print(f"  {monotonic() - start:.1f}s", flush=True)
    if len(summary) != len(STAGES):
        return
    write_json(
        root / "first_token.json",
        {"stages": shift, "prompts": {i: p for i, p, _, _ in probes}},
    )
    if not (root / "summary.json").exists():
        blind_export(root, POLICIES)
    write_json(root / "summary.json", summary)
    report(root)
    print(root / "index.html", flush=True)
