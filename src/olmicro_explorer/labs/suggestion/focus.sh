#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
out=${1:-focus}
[[ $out =~ ^focus[0-9]*$ ]] || exit 2
env/bin/python -m olmicro_explorer.labs.suggestion.focus seed-1337 --device cuda --out "$out"
tar czf "$out.tgz.part" "$out"
mv "$out.tgz.part" "$out.tgz"
sha256sum "$out.tgz" > "$out.sha256"
echo "Exported $out"
