"""Rescore the first generated token on every archived probe without sampling."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch

from ..data.corpus import EXPERIMENTS, read_probes
from ..models.loader import load_model
from ..models.lora import Model
from ..reports.build import report
from ..training.stages import reload
from .probes import write_json


@torch.no_grad()
def measure(root, experiments):
    manifest = json.loads((root / "manifest.json").read_text())
    source = experiments / "judge_dpo_10k.csv"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != manifest["audit"]["sha256"][source.name]
    ):
        raise ValueError("Probe file changed")
    size = manifest["model"].removeprefix("allenai/olmicro-").removesuffix("-base")
    tok, base = load_model(
        size, revision=manifest["revision"], device=manifest["device"].split(":")[0]
    )
    model = Model(base, tok)
    probes = read_probes(source)
    prompts = {i: tok.encode(p, add_special_tokens=False) for i, p, _ in probes}
    summary = json.loads((root / "summary.json").read_text())
    reference = {}
    results = {}
    for stage in ["sft"] + [
        s for s in summary if s != "sft" and not s.startswith("reward_")
    ]:
        print(stage, flush=True)
        reload(model, root / stage, None)
        scores = {}
        for i, prompt in prompts.items():
            state = model.features(prompt)[-1]
            logits = base.get_output_embeddings()(state).float()
            logits.index_fill_(0, model.invalid, -torch.inf)
            prob = logits.softmax(-1).cpu()
            if stage == "sft":
                reference[i] = prob
            ref = reference[i]
            tv = (prob - ref).abs().sum().item() / 2
            # argmax consistently breaks bf16 ties by token ID, unlike topk.
            best = prob.argmax().item()
            top = [best] + [j for j in prob.topk(5).indices.tolist() if j != best][:4]
            scores[i] = {
                "tv": tv,
                "changed": top[0] != ref.argmax().item(),
                "top": [
                    {
                        "token": tok.decode([j]),
                        "p": prob[j].item(),
                        "baseline": ref[j].item(),
                    }
                    for j in top
                ],
            }
        results[stage] = {
            "mean_tv": sum(s["tv"] for s in scores.values()) / len(scores),
            "changed": sum(s["changed"] for s in scores.values()),
            "n": len(scores),
            "probes": scores,
        }
        print(
            f"  TV {results[stage]['mean_tv']:.4%} | changed {results[stage]['changed']}/{len(scores)}",
            flush=True,
        )
    write_json(
        root / "first_token.json",
        {"stages": results, "prompts": {i: p for i, p, _ in probes}},
    )
    report(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Comparison folder with all seven policy adapters")
    parser.add_argument(
        "--experiments",
        type=Path,
        default=EXPERIMENTS,
        help="Folder with the archived probe set judge_dpo_10k.csv (%(default)s)",
    )
    args = parser.parse_args()
    measure(args.run, args.experiments)
