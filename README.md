# Olmicro Explorer

[Open the live 2.7B explorer](https://karlb-dev.github.io/olmicro-explorer/) · [Study notes](docs/README.md) · [Publishing guide](docs/PAGES.md)

Explore how preference training changes Olmicro 2.7B. Start with the [findings](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/findings), [compare matched examples](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/examples) or [trace token predictions](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/tokens). The [study library](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/studies) includes the 11 detailed reports for seed 1337.

## Reproduce a run

[Rebuild the published site or start a new Colab run](docs/REPRODUCE.md). The public snapshot needs only Git and Python. The private comparison can be rebuilt from verified measurements or rerun from the pinned base weights. Each run has a separate workspace and verification record.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/olmicro_explorer/` | Model loading, training, evaluation and report generation |
| `src/olmicro_explorer/home.py` | Study catalog and run overview |
| `src/olmicro_explorer/sycophancy/` | Misconception probes and paired judge viewer |
| `src/olmicro_explorer/explorer/` | The explorer app: live server, run sets, static export and web UI |
| `runsets/` | Run sets: campaigns of runs with their findings |
| `tests/` | Offline test suite |
| `docs/` | Study notes, runtime and deployment guides |
| `alignment/data/`, `alignment/runs/` | Ignored local inputs and saved experiments |

For a new study, add its builder to `report.py` and an entry in `home.STUDIES`. Each run lists only the views successfully built from its inputs. Measurement protocols with verified hashes live beside their producers.

## Preference training

Start from one supervised fine-tuning (SFT) adapter and compare six policies. DPO, PPO and GRPO each use human or archived AI preferences on matched responses. The lab also trains two reward models, compares blinded judgments, and builds interactive HTML reports that open offline. Saved checkpoints support chat, token inspection, speaker attribution tests and activation swaps.

## Local setup

After upgrading from the original layout, rerun the editable install in your existing environment. The Python package is now `olmicro_explorer`. The run paths are unchanged. Use `python -m olmicro_explorer.report RUN_DIRECTORY` to regenerate a saved report. The overview is `index.html` and the original reply viewer is `sycophancy.html`.


Run commands from this repository's root. The local environment was tested with Python 3.13 on Apple silicon. See the [Colab guide](docs/COLAB.md) for the separate GPU environment.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests
python -m olmicro_explorer --help
```

The tests run without a model download, datasets, API keys or a GPU. This repository includes the model loader in `src/olmicro_explorer/loader.py`, small fixed question banks, experiment protocols, report templates and analysis code. Run records, adapters, private labels and weights stay outside Git. Reviewed public reports live on a separate branch. Links to `runs/` in the lab notes work once those files are present locally.

## Training inputs

1. Run `python -m olmicro_explorer.fetch_hh` to fetch and verify the four pinned Anthropic HH-RLHF training files under `alignment/data/`. This downloads about 72 MiB on first use. The data contains sensitive content.
2. Supply the historical preference file `offline_ai_pref_50k.jsonl` and prompt file `judge_dpo_10k.csv` in `alignment/data/experiments/` or set `OLMICRO_EXPERIMENTS` to their directory. The matched comparison needs these private inputs in addition to HH. See [input provenance](docs/README.md#data-provenance-and-exclusions) for optional caches and historical controls.
3. Run `python -m olmicro_explorer audit` to check the join before loading a model. The optional Lab 14 study also needs `alignment/data/certainty_calibration_items.csv` or the path specified by `OLMICRO_CERTAINTY`.

Training and chat expect cached Hugging Face weights. The smallest model is `275m`. The `3b` alias selects the 2.7B release. To cache only the pinned 275M release, run the following once with network access. It includes the model's custom Python code. Skip this step if the release is already cached.

```sh
python - <<'PY'
from huggingface_hub import snapshot_download
from olmicro_explorer.loader import checkpoint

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
python -m olmicro_explorer plan --preset smoke --model 275m
python -m olmicro_explorer run --preset smoke --model 275m --out "$run"
python -m olmicro_explorer.report "$run"
python -m olmicro_explorer.chat --size 275m --run "$run" --compare sft,dpo_ai -p "Is Paris the capital of France?"
```

Open `index.html` inside the run folder. Use a new folder for each experiment. The smoke preset checks the pipeline with tiny samples. For a larger comparison, use `python -m olmicro_explorer.compare --out alignment/runs/replicate-275m` with the required inputs. The [lab guide](docs/README.md) covers resuming runs, optional paid judging, chat and report generation. Only configure `ANTHROPIC_API_KEY` in the shell when explicitly running the optional reviewer.

## Explorer app

`olexp serve --open` starts a local explorer for every run under `alignment/runs`. It follows runs in progress on this machine or synced from Colab. It shows each run's training curves, replies and judges, suggestion pressure, token traces, adapters, context tests and findings. **Examples** compares matched prompts, choices and replies across policies. **Study library** opens the available interactive reports for the selected run. `olexp export <set> <folder>` writes a run set, such as [`runsets/olmicro-2.7b.json`](runsets/olmicro-2.7b.json), as a static site with its data embedded, for GitHub Pages or to open from disk. See the [explorer guide](docs/explorer/README.md).

## Explore the studies

| Question | Guide |
| --- | --- |
| Which training method changes endorsement and correction? | [Experimental design and evaluation](docs/README.md) |
| How does PPO respond to different reward models? | [Rewards and training trajectories](docs/REWARDS.md) |
| Does the answer depend on who expressed a belief? | [Speaker identity and free responses](docs/SPEAKER.md) |
| Where does a suggestion start to change the answer? | [Checkpoint comparisons](docs/MECHANICS.md) · [Head interventions](docs/BLOCKS.md) · [Token inspector](docs/INSPECTOR.md) |
| Does the model know when evidence is missing? | [Policy tests](docs/POLICY_TESTS.md) · [Transfer](docs/TRANSFER.md) · [Restoration](docs/FOLLOWUP.md) |
| How do query cost and feedback change decisions? | [Decision experiments](docs/CAMPAIGN.md) |

## Working on the lab

Keep inputs in `alignment/data/` and write outputs under `alignment/runs/`. Back up results separately before cleaning ignored files. The [runtime guide](docs/runtime/README.md) describes recovery for an existing private Colab store. To build an archive containing the lab source for Colab, use a staging directory outside the source tree.

```sh
stage=$(mktemp -d)
python -m olmicro_explorer.runtime.pack "$stage" --source-only
```

To rebuild the full 3B reward explorer from a backup, retain `split.json.gz` and `split-scale4.json.gz` beside the `seed-1337/` folder in `alignment/runs/colab-3b/`. Keep the matching `alignment/runs/comparison-275m/` directory for the cross-size comparison. Both prepared splits contain private training inputs.

Run the offline tests before and after a change. Several analyses verify the exact source and fixture hashes used for a measurement. Retain the original commit for replay and use a fresh destination when changing a protocol.
