#!/bin/bash
# On a new Colab runtime, mount Drive first and run this file from MyDrive/olmicro.
set -euo pipefail
store=/content/drive/MyDrive/olmicro
work=${OLMICRO_WORK:-/content/olmicro}
mountpoint -q /content/drive || { echo 'Mount Google Drive first.' >&2; exit 1; }
test -r "$store/catalog.json"
mkdir -p "$work"
cd "$work"
if [ -d alignment ] && ! test -f .olmicro-managed; then
  echo 'An existing workspace is here. Use a fresh OLMICRO_WORK path.' >&2
  exit 1
fi
if test -f .olmicro-ready; then
  echo "Workspace already restored. Run source $work/activate.sh"
  exit 0
fi
python -c 'import sys; assert sys.version_info[:2]==(3,13), "Use a Python 3.13 Colab image for this wheel set"'
touch .olmicro-managed
python "$store/store.py"
python -m venv --without-pip --system-site-packages env
wheel_dir="$store/cache/wheels-py313"
(cd "$wheel_dir"; sha256sum -c SHA256SUMS)
uv pip install --offline --no-index --python env/bin/python --no-deps "$wheel_dir"/*.whl
cp olmicro_explorer/runtime/activate.sh ./activate.sh
source ./activate.sh
python -m olmicro_explorer.runtime.bases "$store" --cache "$HF_HOME/hub" --offline
python -m olmicro_explorer.runtime.recover
python -m olmicro_explorer.runtime.verify
touch .olmicro-ready
echo "Ready. Run source $work/activate.sh"
