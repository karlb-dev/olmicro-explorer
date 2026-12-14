#!/usr/bin/env bash
# Private parent checkpoints. The destination and optional backup hold sensitive material.
set -euo pipefail
work=${1:?Parent checkpoint directory}
out=${2:?trajectory output}
backup=${3:-}
mkdir -p "$out"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
for run in small-2718 small-3141 big-2718; do
    size=275m
    if [[ $run == big* ]];then size=3b;fi
    python -m olmicro_explorer.labs.methods.trajectory "$work" "$out" --size "$size" --seed "${run##*-}"
    if [[ -n "$backup" ]];then
        mkdir -p "$backup"
        (cd "$out" && tar -czf "$run.tgz.tmp" "$run" && mv "$run.tgz.tmp" "$run.tgz" && sha256sum "$run.tgz" > "$run.sha256")
        cp "$out/$run.tgz" "$out/$run.sha256" "$backup/"
        (cd "$backup" && sha256sum -c "$run.sha256")
    fi
done
echo "Finished training trajectories"
