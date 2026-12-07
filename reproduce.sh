#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project"
python_cmd="${PYTHON_BIN:-python3.12}"
venv="${BESS_VENV:-$project/.venv}"
if [[ ! -x "$venv/bin/python" ]]; then
    "$python_cmd" -m venv "$venv"
fi
"$venv/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
if [[ $# -eq 0 ]]; then
    set -- smoke
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$venv/bin/python" scripts/reproduce_public.py "$@"
