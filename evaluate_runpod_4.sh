#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/hrr-matplotlib}"
py="${PYTHON:-python3}"
local_py="$HOME/Documents/Codex/2026-10-28/in/outputs/python-libraries/.venv/bin/python"
if [[ -z "${PYTHON:-}" && -x "$local_py" ]]; then
  py="$local_py"
fi
model=results/runpod_4/best_model.pt
"$py" - <<'PY'
from pathlib import Path
from zipfile import ZipFile
with ZipFile('results/runpod_4/HRR4.zip') as z:
    for subset in ('val','test'):
        name = f'data/processed_variable/{subset}.npz'
        if Path(name).read_bytes() != z.read(name):
            raise SystemExit(f'Data differ from training archive: {name}')
PY
for split in val test; do
  "$py" analyze_model.py --checkpoint "$model" --split "$split" --device cpu
done
"$py" visualize_model.py --checkpoint "$model" --sample 0 --evaluate --no-show --device cpu
