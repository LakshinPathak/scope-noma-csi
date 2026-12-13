#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY=python3; fi

DATA_CSI="$ROOT/data/scope_dataset_csi_v1.npz"
if [[ ! -f "$ROOT/models/scope_slm_csi.pt" ]]; then
  echo "Generating CSI-labelled dataset (quick) and training SLM..."
  "$PY" src/generate_dataset.py --samples 400 --csi-error 0.1 \
    --output "$DATA_CSI"
  "$PY" src/train_models.py --data "$DATA_CSI" --epochs 4 --slm-only --slm-out scope_slm_csi.pt
fi

"$PY" src/run_benchmarks.py --quick --with-csi --with-sic-eh --with-hetero
"$PY" src/prepare_plot_data.py
"$PY" src/plot_results.py
printf '\nCSI quick sweeps, aggregation, and figures complete.\n'