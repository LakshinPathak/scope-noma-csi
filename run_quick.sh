#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY=python3; fi
"$PY" src/run_benchmarks.py --quick
"$PY" src/prepare_plot_data.py
"$PY" src/run_ablation.py --quick
"$PY" src/plot_results.py
"$PY" src/generate_report_artifacts.py
printf '\nQuick benchmark, figures, and tables regenerated.\n'
