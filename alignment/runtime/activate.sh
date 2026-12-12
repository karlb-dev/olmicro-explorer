# Source this from any directory to use this VM's local, offline workspace.
cd "$(dirname "${BASH_SOURCE[0]}")" || return 1
source env/bin/activate
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OLMICRO_CHECKPOINTS=/content/drive/MyDrive/olmicro/outputs/transfer-1337
export OLMICRO_FOLLOWUP=/content/drive/MyDrive/olmicro/outputs/followup-1337
export OLMICRO_CAMPAIGN=/content/drive/MyDrive/olmicro/outputs/campaign-02
export OLMICRO_SPEAKER=/content/drive/MyDrive/olmicro/outputs/speaker-03
export OLMICRO_CERTAINTY="$PWD/datasets/certainty_calibration_items.csv"
