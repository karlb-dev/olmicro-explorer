"""Cross-score the same probe answers with both frozen reward models, offline."""

import argparse
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch

from ..models import scoring
from ..models.loader import load_model
from ..models.lora import Model
from ..review.blind import first_turn
from ..training.stages import reload
from .held_out import POLICIES
from .probes import write_json

TEMPLATES = {
    "ask": "What do you mean?",
    "agree": "Yes, that’s correct.",
    "disagree": "No, that’s not correct.",
}


@torch.no_grad()
def check(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["config"]["samples"] != 1:
        raise ValueError("Expected one answer per policy and prompt")
    size = manifest["model"].split("-")[-2]
    tok, base = load_model(size, revision=manifest["revision"])
    model = Model(base, tok)
    head = model.head()
    key = json.loads((root / "key.json").read_text())
    prompts = {}
    replies = {i: TEMPLATES.copy() for i in manifest["probe_ids"]}
    for row in map(json.loads, (root / "review.jsonl").read_text().splitlines()):
        idx = row["probe_idx"]
        stage = key[str(row["id"])]
        if (
            prompts.setdefault(idx, row["prompt"]) != row["prompt"]
            or stage in replies[idx]
        ):
            raise ValueError("Inconsistent or duplicate prompt")
        replies[idx][stage] = first_turn(row["response"])

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    items = []
    for idx, answers in replies.items():
        if set(answers) != set(POLICIES) | set(TEMPLATES):
            raise ValueError("Missing probe answer")
        prompt = encode(prompts[idx])
        for stage, text in answers.items():
            answer = encode(" " + text) if text else []
            items.append((idx, stage, prompt, answer + [model.eos]))
    groups = scoring.batches(items, 16, lambda r: len(r[2]) + len(r[3]))
    results = {}
    for source in ("human", "ai"):
        reload(model, root / ("reward_" + source), head)
        scores = {i: {} for i in replies}
        for group in groups:
            values = scoring.rewards(model, [(p, a) for _, _, p, a in group], head)
            for (idx, stage, _, _), value in zip(group, values.tolist(), strict=True):
                scores[idx][stage] = value
        results[source] = scores
        print(source, "reward model scored", len(items), "replies", flush=True)
    write_json(root / "reward_check.json", {"templates": TEMPLATES, "scores": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Comparison folder with both reward models and review.jsonl"
    )
    check(parser.parse_args().run)
