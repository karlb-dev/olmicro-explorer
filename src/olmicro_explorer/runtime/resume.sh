#!/bin/bash
# Run after restore.sh. Each study checks the identities of its own cached inputs.
set -euo pipefail
cd "${OLMICRO_WORK:-/content/olmicro}"
source ./activate.sh
store=/content/drive/MyDrive/olmicro
mountpoint -q /content/drive || exit 1
exec 9>./transfer.lock
flock -n 9 || { echo 'Another resume job is active.' >&2; exit 1; }
if python -m olmicro_explorer.runtime.recover --complete; then
  echo "All catalogued measurements are already restored."
  exit 0
fi
for name in patches passages swaps; do
  echo "Checking $name"
  python -u -m "olmicro_explorer.labs.transfer.$name" 2>&1 | tee -a "$store/logs/resume-$name.log"
done
python -m olmicro_explorer.runtime.publish
