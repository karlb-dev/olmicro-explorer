#!/usr/bin/env bash
# Run after replicate.sh. The two scripts share the verified weight digests.
set -euo pipefail
folder=$1
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
for size in big small; do
  for seed in 2718 3141; do
    python -m olmicro_explorer.labs.research.conflict_panel "$folder" --size "$size" --seed "$seed"
  done
done
(cd "$folder" && tar -czf panel.tgz panel && sha256sum panel.tgz > panel.sha256)
if [[ -n "${2:-}" ]]; then
  cp "$folder"/panel.{tgz,sha256} "$2/"
  (cd "$2" && sha256sum -c panel.sha256)
fi
echo 'Finished conflict panel'
