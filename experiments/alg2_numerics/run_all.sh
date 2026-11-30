#!/usr/bin/env bash
# Runs every Algorithm 2 experiment (about 3 minutes in total). Deterministic: fixed seeds.
set -euo pipefail
cd "$(dirname "$0")"
python3 e0_checks.py
python3 e1_e2_rotation.py
python3 e3_paper_examples.py
