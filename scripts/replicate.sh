#!/usr/bin/env bash
# The HF cache and both releases must already be present. See docs/REPLICATIONS.md.
set -euo pipefail
split=${1:?Supply the private split.json.gz}
out=${2:?Supply a new campaign directory}
backup=${3:-}
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$out"
if [[ -n "$backup" ]]; then mkdir -p "$backup"; fi
for seed in 2718 3141; do
  for size in 3b 275m; do
    if [[ $size == 3b ]]; then run=big-$seed; else run=small-$seed; fi
    python -m olmicro_explorer.labs.research.replicate "$split" "$out" --size "$size" --seed "$seed"
    tar -C "$out" -czf "$out/$run.tgz.partial" "$run" "plans/$run"
    mv "$out/$run.tgz.partial" "$out/$run.tgz"
    (cd "$out" && sha256sum "$run.tgz" > "$run.sha256")
    if [[ -n "$backup" ]]; then
      cp "$out/$run.tgz" "$out/$run.sha256" "$backup/"
      (cd "$backup" && sha256sum -c "$run.sha256")
    fi
  done
done
echo 'Finished matched replications'
