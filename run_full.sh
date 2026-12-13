#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
python src/generate_dataset.py --samples 3000
python src/train_models.py --epochs 15 --batch-size 128
python src/run_benchmarks.py
python src/prepare_plot_data.py
python src/run_sca_diagnostics.py
python src/run_ablation.py
python src/plot_results.py
python src/generate_report_artifacts.py
printf '\nFull SCA benchmark, diagnostics, figures, and tables regenerated.\n'
