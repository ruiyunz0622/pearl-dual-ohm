#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/alg3-mpl}"
mkdir -p results figures "$MPLCONFIGDIR"
"${PYTHON:-python3}" experiment.py "$@"
if [[ "${1:-}" != "--checks-only" ]]; then
    "${PYTHON:-python3}" plots.py
fi
