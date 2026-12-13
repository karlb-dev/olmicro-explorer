#!/usr/bin/env bash
# Entry point for a Git checkout on Colab. Mount Drive in the notebook first.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$repo/src" PYTHONUNBUFFERED=1
export HF_HOME="${OLMICRO_HF_HOME:-$repo/hf}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export OLMICRO_STORE="${OLMICRO_STORE:-/content/drive/MyDrive/olmicro}"
case "${1:-}" in
    ""|--help|-h|snapshot) exec python -m olmicro_explorer.runtime.reproduce "$@" ;;
esac

python -c 'import sys; assert sys.version_info[:2] == (3,13), "Use the Python 3.13 Colab runtime"'
wheels="$OLMICRO_STORE/cache/wheels-py313"
if [[ ! -d "$wheels" ]]; then
    echo "Mount the private Drive store first. Missing $wheels" >&2
    exit 1
fi
lock="$repo/scripts/colab-wheels.sha256"
(cd "$wheels" && sha256sum -c "$lock")
env="$repo/.venv-colab"
if [[ ! -x "$env/bin/python" ]]; then
    python -m venv --without-pip --system-site-packages "$env"
fi
packages=()
while read -r hash wheel; do
    packages+=("$wheels/$wheel")
done < "$lock"
uv pip install --offline --no-index --python "$env/bin/python" --no-deps "${packages[@]}"
exec "$env/bin/python" -m olmicro_explorer.runtime.reproduce "$@"
