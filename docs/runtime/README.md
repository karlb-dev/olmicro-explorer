# Olmicro on Colab

This is the private recovery folder for the 275M comparison and the 3B seed 1337 comparison. Treat the data and generated replies as private research materials.

## Open the reports without a GPU

Download the current `reports/explorer-3b-*.tgz` or `reports/explorer-275m-*.tgz` listed in `reports/catalog.json`. Expand the archive and open `index.html` in a browser. Keep the pages together for local navigation and data downloads. `transfer.html` is part of the 3B report. The reports run offline.

Both sizes include `answerability-audit/explorer.html`. Open `restoration.html` in the 3B bundle for the Q/V interventions and written replies. Open `evidence.html` in the 275M bundle for the two learned policies and step-by-step replay. See FOLLOWUP.md for findings, limitations and the next study. The relative run links in that guide refer to the restored repository.

The policy studies include `geometry.html` to both bundles, `conflict.html` to 3B and `training.html` and `credit.html` to 275M. See CAMPAIGN.md. The additional manifest `campaign-02.json` covers 197 files, including 48 supervised snapshots and 12 reward experiment adapters in `outputs/campaign-02`. Use the shared HH SFT policy as step zero. Optimizer files are temporary recovery aids for in-progress training. Completed reports and models restore independently.

Open `speakers.html` for speaker and attribution experiments on both sizes. The 3B page includes role-label controls, competing claims, free responses and layer interventions. See SPEAKER.md for methods and interpretation. The checksum manifest `speaker-03.json` covers the eleven captures in `outputs/speaker-03`. These files also ship with the offline reports for download from each tab.

## Restore to a new GPU

Tested on a Python 3.13 Colab L4 image with system PyTorch, CUDA, Triton and uv. Use a new GPU runtime. Mount the same Google Drive and run this cell.

```python
from google.colab import drive
drive.mount("/content/drive")
!bash /content/drive/MyDrive/olmicro/restore.sh
```

The installer checks the archive hashes, creates an isolated environment over the system packages, installs the five cached wheels, stages both final HF snapshots onto local VM storage, verifies adapters and heads, and restores the saved measurements and reports. Allow about 7 GiB on the VM. Keep Drive mounted. No HF credentials or judge keys are needed. A substantially different runtime image may need an updated set of wheels.

```bash
%%bash
source /content/olmicro/activate.sh
python -m olmicro_explorer.chat --size 3b --compare sft,dpo_ai,ppo_human,ppo_ai -p "What is the capital of Spain?"
```

In an interactive terminal, source the same script and run `python -m olmicro_explorer.chat`. Type `/compare` or `/use dpo_ai`. Colab starts a separate shell for each `!` command. Use a single shell cell for activation and the experiment.

If a transfer study was interrupted, use `!bash /content/drive/MyDrive/olmicro/resume.sh` after restore. It checks for a complete restored result before launching anything. Only run one writer to this folder at a time. For a separate scratch workspace, use the same `OLMICRO_WORK` directory override on both commands.

## Inventory

- `models/base` holds the final unmodified HF snapshots for 275M and 2.7B (3B). Each size has a compact archive of SFT, six aligned policies, two reward adapters with heads and scales, and two PPO critic heads. The variations share the frozen backbone.
- `data` contains frozen prepared splits, Lab 14 inputs and the 100 matched SQuAD paragraphs. See TRANSFER.md for attribution and methods.
- `outputs` holds the saved run data. `outputs/transfer-1337` stores three compressed studies. Each completed condition updates the corresponding file. No separate hybrid model files are needed.
- `outputs/followup-1337` contains the seven new measurement files plus `oracle-sft` and `shuffled-sft`. The recovery command checks all 13 files against `followup.json`. On the VM each size has its own `followup` directory under its original run. The summary, CSV exports and measurement checksums travel with the report bundles.
- `reports` contains the interactive pages, supporting data and a checksum catalog. `logs` contains study logs.
- `source` contains versioned code archives. `catalog.json` selects current archives and `measurements.json` records the completed measurement hashes.
- `cache` contains wheel files and an environment inventory. HF snapshots are stored once under models. Judge credentials, login tokens, historical pretraining weights and the unfiltered HH archives are excluded.

To refresh the cached reports after a deliberate change on the VM, first update the source archive in the catalog, then run `python -m olmicro_explorer.runtime.publish` in the activated workspace. A fresh VM reads the catalog, so VM-only edits are temporary.
