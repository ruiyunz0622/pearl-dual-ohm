#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/alg3-mpl}"
mkdir -p results figures "$MPLCONFIGDIR"
if [[ "${1:-}" == "--g3-only" ]]; then
    "${PYTHON:-python3}" g3_caps.py
    "${PYTHON:-python3}" plots.py --g3-only
    exit 0
fi
"${PYTHON:-python3}" experiment.py "$@"
if [[ "${1:-}" != "--checks-only" ]]; then
    "${PYTHON:-python3}" g3_caps.py
    "${PYTHON:-python3}" plots.py
fi
