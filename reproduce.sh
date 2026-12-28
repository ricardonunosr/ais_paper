#!/usr/bin/env bash
# Reproduce all experiments. Expect roughly 4-5 h (tier A) + 2 h (tier B) on a laptop RTX GPU.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

$PY scripts/bench.py --epochs 5 --preheat 60
$PY scripts/run_grid.py tierA
$PY scripts/run_grid.py tierB
