#!/usr/bin/env bash
# Inside the existing Colab workspace, after checkpoints.py has verified the weights.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
out=seed-1337/mechanics
env/bin/python -m olmicro_explorer.labs.suggestion.study seed-1337 --out "$out" --device cuda --batch 32 --resume \
  --models pretrain midtrain base sft dpo_human dpo_ai ppo_human ppo_ai grpo_human grpo_ai
tar czf mechanics.tgz.part -C seed-1337 mechanics
mv mechanics.tgz.part mechanics.tgz
sha256sum mechanics.tgz > mechanics.sha256
echo "Finished mechanics"
