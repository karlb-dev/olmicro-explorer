# Olmicro Explorer

A research lab for studying how preference tuning changes an Olmicro model's answers. Does a model that agrees less with a mistaken user actually correct the mistake, or does it just stop answering?

Start from one supervised fine-tuning (SFT) adapter and compare six policies. DPO, PPO and GRPO each use human or archived AI preferences on matched responses. The lab also trains two reward models, compares blinded judgments, and builds interactive HTML reports that open offline. Saved checkpoints support chat, token inspection, speaker attribution tests and activation swaps.

## Local setup

Run commands from this repository's root. The local environment was tested with Python 3.13 on Apple silicon. See the [Colab guide](alignment/COLAB.md) for the separate GPU environment.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s alignment -t .
python -m alignment --help
```

The tests run without a model download, datasets, API keys or a GPU. This repository includes the model loader in `basic_inference/olmicro.py`, small fixed question banks, experiment protocols, report templates and analysis code. Generated reports, run records, adapters, private labels and model weights stay outside Git. Links to `runs/` in the lab notes work once those files are present locally.

## Training inputs

1. Run `python -m alignment.fetch_hh` to fetch and verify the four pinned Anthropic HH-RLHF training files under `alignment/data/`. This downloads about 72 MiB on first use. The data contains sensitive content.
2. Supply the historical preference file `offline_ai_pref_50k.jsonl` and prompt file `judge_dpo_10k.csv` in `alignment/data/experiments/` or set `OLMICRO_EXPERIMENTS` to their directory. The matched comparison needs these private inputs in addition to HH. See [input provenance](alignment/README.md#data-provenance-and-exclusions) for optional caches and historical controls.
3. Run `python -m alignment audit` to check the join before loading a model. The optional Lab 14 study also needs `alignment/data/certainty_calibration_items.csv` or the path specified by `OLMICRO_CERTAINTY`.

Training and chat expect cached Hugging Face weights. The smallest model is `275m`. The `3b` alias selects the 2.7B release. To cache only the pinned 275M release, run the following once with network access. It includes the model's custom Python code. Skip this step if the release is already cached.

```sh
python - <<'PY'
from huggingface_hub import snapshot_download
from basic_inference.olmicro import checkpoint

repo, options = checkpoint("275m")
snapshot_download(repo, revision=options["revision"], allow_patterns=[
    "config.json", "configuration_olmicro.py", "modeling_olmicro.py",
    "model.safetensors", "tokenizer.json", "tokenizer_config.json",
])
PY
```

## Run a small experiment

```sh
run=alignment/runs/smoke-local
python -m alignment plan --preset smoke --model 275m
python -m alignment run --preset smoke --model 275m --out "$run"
python -m alignment.report "$run"
python -m alignment.chat --size 275m --run "$run" --compare sft,dpo_ai -p "Is Paris the capital of France?"
```

Open `index.html` inside the run folder. Use a new folder for each experiment. The smoke preset checks the pipeline with tiny samples. For a larger comparison, use `python -m alignment.compare --out alignment/runs/replicate-275m` with the required inputs. The [lab guide](alignment/README.md) covers resuming runs, optional paid judging, chat and report generation. Only configure `ANTHROPIC_API_KEY` in the shell when explicitly running the optional reviewer.

## Explore the studies

| Question | Guide |
| --- | --- |
| Which training method changes endorsement and correction? | [Experimental design and evaluation](alignment/README.md) |
| How does PPO respond to different reward models? | [Rewards and training trajectories](alignment/REWARDS.md) |
| Does the answer depend on who expressed a belief? | [Speaker identity and free responses](alignment/SPEAKER.md) |
| Where does a suggestion start to change the answer? | [Checkpoint comparisons](alignment/MECHANICS.md) · [Head interventions](alignment/BLOCKS.md) · [Token inspector](alignment/INSPECTOR.md) |
| Does the model know when evidence is missing? | [Policy tests](alignment/POLICY_TESTS.md) · [Transfer](alignment/TRANSFER.md) · [Restoration](alignment/FOLLOWUP.md) |
| How do query cost and feedback change decisions? | [Decision experiments](alignment/CAMPAIGN.md) |

## Working on the lab

Keep inputs in `alignment/data/` and write outputs under `alignment/runs/`. Back up results separately before cleaning ignored files. The [runtime guide](alignment/runtime/README.md) describes recovery for an existing private Colab store. To build an archive containing the lab source for Colab, use a staging directory outside the source tree.

```sh
stage=$(mktemp -d)
python -m alignment.runtime.pack "$stage" --source-only
```

To rebuild the full 3B reward explorer from a backup, retain `split.json.gz` and `split-scale4.json.gz` beside the `seed-1337/` folder in `alignment/runs/colab-3b/`. Keep the matching `alignment/runs/comparison-275m/` directory for the cross-size comparison. Both prepared splits contain private training inputs.

Run the offline tests before and after a change. Several analyses verify the exact source and fixture hashes used for a measurement. Retain the original commit for replay and use a fresh destination when changing a protocol.
