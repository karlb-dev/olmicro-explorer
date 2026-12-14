#!/usr/bin/env bash
# Run inside the uploaded workspace on an already connected CUDA runtime.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
python=env/bin/python
seed=${1:-1337}
[[ $seed =~ ^[0-9]+$ ]] || exit 2
run=seed-$seed
mkdir -p exports
args=(--device cuda --checkpoint-layers --model 3b --prepared split.json.gz --seed "$seed" --out "$run")
resume=()
if [[ -f $run/manifest.json ]]; then resume=(--resume); fi
echo "Training $run"
"$python" -m olmicro_explorer.training.compare "${args[@]}" "${resume[@]}" --through train

# Keep each download small enough for the Colab contents API.
for stage in "$run"/*/trained.json; do
    folder=$(dirname "$stage")
    archive=exports/$run-$(basename "$folder").tgz
    tar czf "$archive.part" "$run/manifest.json" "$folder"
    mv "$archive.part" "$archive"
done
"$python" -m olmicro_explorer.evaluation.cues "$run" --device cuda
"$python" -m olmicro_explorer.training.compare "${args[@]}" --through ready --resume
"$python" -m olmicro_explorer.evaluation.reward_check "$run"
"$python" -m olmicro_explorer.reports "$run"
test -s "$run/index.html"
tar --exclude='*.safetensors' -czf exports/"$run".tgz.part "$run"
mv exports/"$run".tgz.part exports/"$run".tgz
(cd exports && sha256sum "$run"*.tgz > "$run.sha256.part" && mv "$run.sha256.part" "$run.sha256")
echo "Finished $run"
