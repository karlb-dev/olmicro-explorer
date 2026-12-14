# Reproduce the 2.7B comparison

The public snapshot, the historical measurements and a new training run answer different questions. Each command below uses the checked-out Python package. None restores archived source, calls a judge, publishes to Pages or writes into a reference catalog.

| Command | What it tests | Inputs | Output |
| --- | --- | --- | --- |
| `snapshot` | Can a reader rebuild the full public Explorer? | Public source tree and site dependencies | `site/index.html` |
| `reference` | Can this code regenerate the original 37-file comparison? | Frozen private measurements, adapters, splits and reviews for both sizes | Both offline explorers, `site/index.html` and `reference.json` |
| `train --smoke` | Does every training arm run on this VM? | Base 2.7B checkpoint, short prefixes of the prepared split | 13 updates, 28 responses and a small unrated viewer |
| `train` | Do the core results hold up from base weights? | Base 2.7B checkpoint, prepared split and Lab 14 questions | 1,664 updates, 1,750 responses, seven policy profiles, adapter geometry, answerability audit and layer interventions |
| `train --rewards` | How well do the models generalize to a separate HH sample? | Same plus 1,536 held-out pairs and expanded-split exclusions | All the above plus the reward and PPO explorer |

The Git repository contains public results, source, model revisions, checksums and question banks. The private runs include HH text, historical AI preferences, reviews and training artifacts. A public clone alone cannot recreate those inputs. For the original split, see [Training inputs](../README.md#training-inputs).

## From GitHub to an offline site

Use a source ZIP or shallow clone. The public path needs Python 3.11 or newer with NumPy and markdown-it-py. It reads the verified public collection locally.

```sh
git clone --branch main --depth 1 https://github.com/karlb-dev/olmicro-explorer.git
cd olmicro-explorer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-site.txt
PYTHONPATH=src python -m olmicro_explorer.runtime.reproduce snapshot reproductions/public
```

Open `reproductions/public/site/index.html` in a browser. This uses the [same builder as Pages](PAGES.md). The [Answer](ANSWER_LAB.md) and [Methods](METHOD_LAB.md) labs also have single-file reports that build with only standard Python.

## Using an existing checkout

After pulling a package reorganization, refresh a training environment with `python -m pip install -e .`. For a site-only build, keep using `requirements-site.txt` and `PYTHONPATH=src`. In saved notebooks, update the module after `python -m olmicro_explorer.` as follows.

| Previous module | Current module |
| --- | --- |
| `compare` | `training.compare` |
| `method_lab.suite` | `labs.methods.suite` |
| `answer_lab.portable` | `labs.answers.portable` |
| `reward_lab.prepare` | `labs.rewards.prepare` |

Resume an unfinished run from the commit that created its plan. For a new experiment use a fresh output directory. Report readers can accept older measurements when the exact file hashes match a reviewed mapping in [legacy_sources.json](../src/olmicro_explorer/legacy_sources.json). Keep the original plans and recorded hashes intact.

## Colab from a clean runtime

Use Python 3.13 with an L4 for training. Mount the authorized Drive in one notebook cell.

```python
from google.colab import drive
drive.mount("/content/drive")
```

In a new cell, clone the code once and reproduce the historical site first.

```bash
%%bash
set -euo pipefail
cd /content
git clone --branch main https://github.com/karlb-dev/olmicro-explorer.git
cd olmicro-explorer
bash scripts/colab.sh reference /content/reference
```

The launcher creates `.venv-colab` over the Colab system packages, verifies five pinned wheels and installs only those wheels offline. Training stages only the 2.7B base, checked against `runtime/bases.json`, with no Hub downloads. Set `OLMICRO_HF_HOME` to reuse a cache elsewhere on the VM. The default store is `/content/drive/MyDrive/olmicro`. Set `OLMICRO_STORE` to use another mounted copy. Keep the active workspace on VM disk, separate from the store.

The reference command requires the reviewed `data/prepared`, `outputs` and `models` archives, the four inventories listed in `runtime/reference_inputs.json` and their files. It restores no HTML. It renders both model sizes and applies the existing public export profile. It compares the 37 files to the historical `report_commit` in `runtime/reference_inputs.json`. This baseline stays fixed as the live design changes. Use a full clone for this replay so that the historical commit is available. `reference.json` records both blob hashes for every differing file, the source commit, input hashes and comparison details. The comparison requires exact text, integer counts and data structure. It allows absolute floating-point error up to 1e-12 and a different recorded NumPy version in the audit. Use `--exact` for byte identity. Missing pages, changed links or larger errors fail the command. Run in a new directory each time.

### Fresh data

In a subsequent cell run the smoke check, then the full run. Use a unique archive path. The optional `--archive` creates the directory, writes a private compressed bundle, verifies its SHA-256 and records `archive.json`. For a reference replay it saves the exported site and comparison record. For training it saves the prepared split files, raw results, weights, reports and validation record. The active VM holds the only copy until archival completes.

```bash
%%bash
set -euo pipefail
cd /content/olmicro-explorer
bash scripts/colab.sh train /content/smoke --smoke
bash scripts/colab.sh train /content/run-1337 --rewards \
  --archive "/content/drive/MyDrive/olmicro/reproductions/$(date -u +%Y%m%d-%H%M%S)-1337" \
  2>&1 | tee /content/run-1337.log
```

Look for `Completed train` and exit status zero. The first cold CUDA step can spend several minutes compiling kernels. `index.html` may exist earlier. The per-stage `metrics.jsonl` and `trained.json` files track progress. Full-run update counts are 384 for SFT, 288 per DPO policy, 256 per reward model, then 48 per PPO and GRPO policy. Each pair runs human then AI feedback. Evaluation uses 256 matched HH pairs and 250 prompts per policy. Both frozen reward models cross-score all seven replies and three controls per prompt. The model-internals study uses the final base and seven policies. The historical site also includes earlier pretraining checkpoints, head experiments, speaker studies, transfer tests and reviews. Those are replayed by `reference`. They are not inferred from fresh replies.

Open `/content/run-1337/alignment/runs/colab-3b/seed-1337/index.html`. No previous ratings are copied to new reply IDs. To repeat with a different optimization and generation seed, use a new workspace and `--seed 1338`. The split stays fixed. To resume an interrupted job, first confirm its process has exited, then repeat the same train command with `--resume`. The launcher checks the workspace plan and the trainer compares manifests. Completed stages reload. Partial stages restart. The optional archive destination must still be unused.

### Verify against the historical run

```bash
%%bash
set -euo pipefail
cd /content/olmicro-explorer
rel=alignment/runs/colab-3b/seed-1337
PYTHONPATH=src .venv-colab/bin/python -m olmicro_explorer.runtime.validation \
  "/content/run-1337/$rel" --against "/content/reference/$rel" \
  --studies --out /content/comparison.json
```

This strict check covers the training manifest, stage metrics and prompt order, adapters and heads, held-out measurements, first-token scores, generated text and reward and cue scores. Timing varies. Blind review IDs are randomly shuffled, so the validator reconstructs the policy, prompt and sample join. Any changed check is listed and returns a nonzero exit status. Results can change across GPU types, package versions or seeds. The exit code checks the core comparison. The optional `--studies` section separately reports exact equality of layer measurements, saved arrays and extended reward scores. It compares the card and answerability tasks by policy and presentation, keeping a transition into or out of a tie separate from a reversal between unique winners. These checks use probabilities conditional on the listed options. They do not test which token would win over the full vocabulary. Cross-device study differences are reported in the JSON and do not change the core exit code.

## Reconstruct private inputs

On a machine with the original HH and preference files, the pinned tokenizer and an installed environment, regenerate the split in a new folder. Keep the historical inputs read-only.

```sh
mkdir -p reproductions/inputs
HF_HUB_OFFLINE=1 python -m olmicro_explorer.data.splits --model 3b \
  --out reproductions/inputs/split.json.gz
shasum -a 256 reproductions/inputs/split.json.gz
```

The original split SHA-256 is `a3906b4f32adfdc32569d0fb4972b7aa6b9ee84a0d7a6d9a116e8a6ca818d029`. The separate reward holdout is generated by [labs.rewards.prepare](REWARDS.md) with a matching manifest and `split-scale4.json.gz`. Its digest is `363a889be1e561787dbbc2eac5d182f1bd7ccde85dc6d449a0eb5eefad4c0588`. The Colab `--rewards` option reads that input from `data/holdout-363a889be1e56178.json.gz` in the private store. Omit the option to skip the extended reward test.

For CUDA outside Colab with compatible dependencies and an already cached pinned model, use the Python entry point directly. Supply `--prepared PATH` and `--certainty PATH` instead of mounting Drive. The smoke test needs only `--prepared`. This mode uses the files you supply and skips Drive-specific reward expansion. The local Apple-silicon quick start remains in the [README](../README.md#run-a-small-experiment).
