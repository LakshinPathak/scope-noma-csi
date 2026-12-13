# SCOPE-NOMA

Research code for **SCOPE-NOMA** and the **imperfect / stale CSI** extension:

**SCOPE-NOMA: Reconfiguration-Aware SWIPT-NOMA Optimization via Event-Triggered SLM Planning and Successive Convex Approximation**

The repository contains the fixed-directed-SIC SCA solver, structured SLM planner, baseline implementations, trained weights, raw Monte Carlo records, publication figures, MATLAB plotting code, evaluation scripts, tests, and machine-readable result tables.

## What is implemented

The simulator models an eight-user, four-resource-block downlink. Every resource block hosts one two-user power-domain NOMA group. Receivers use power-splitting SWIPT with a nonlinear saturating harvester. The channel evolves over time and may experience abrupt attenuation events.

SCOPE-NOMA uses a 120,576-parameter structured small language model to rank matching templates and decode four SIC-direction tokens. The current directed graph is retained until the physical feasibility or relative-channel-change trigger fires. The controller then evaluates the top five SLM candidates. If none can satisfy the hard rate and harvested-energy requirements, a one-exchange minimum-change repair searches the local matching neighborhood.

The continuous layer is a fixed-directed-SIC successive convex approximation solver. It does not use the finite grid search from the earlier checkpoint. For a fixed pair and SIC direction, the nonlinear energy floor is inverted to obtain the largest feasible information-decoding ratio. This removes the power-splitting variable from the remaining optimization. The first-decoded user's power is then optimized over a difference-of-concave rate objective. Each SCA iteration replaces the concave interference logarithm with its tangent upper bound and solves the resulting one-dimensional concave surrogate over a convex interval.

## Final default comparison

The main dynamic experiment uses six independent 160-slot trajectories, or 960 slots per method.

| Method | Utility | Exhaustive retention | Outage | Graph changes | SLM invocation |
|---|---:|---:|---:|---:|---:|
| **SCOPE-NOMA** | **6.887** | **98.64%** | **2.84%** | **11.98%** | **23.23%** |
| Direct-SLM | 4.672 | 66.90% | 6.17% | 73.54% | 100% |
| Attn-SIC | 5.115 | 73.25% | 5.36% | 71.98% | 100% |
| Fitted-Q | 5.019 | 71.88% | 5.55% | 70.42% | 100% |
| CDP-SCA | 5.125 | 73.40% | 4.84% | 64.48% | 0% |
| Random-SCA | 3.135 | 44.90% | 7.45% | 98.75% | 0% |
| OMA-SWIPT | 1.914 | 27.42% | 11.93% | 0% | 0% |
| Exhaustive-SCA | 6.982 | 100% | 2.81% | 3.33% | 100% |

SCOPE-NOMA removes 76.77% of the SLM calls required by per-slot Direct-SLM control. The held-out matching-template recall is 56.89% at top 1, 85.78% at top 3, 89.11% at top 5, and 94.22% at top 10 over 450 test states. SIC-direction token accuracy is 99.72%.

## Component ablation

The ablation replays the exact 960 default channel slots. Full SCOPE-NOMA reaches utility 6.887. Removing the trigger gives 6.598 utility and 55.31% graph changes. Removing repair gives 6.612 utility and 3.41% outage. Triggered top-1 planning gives 6.787 utility. The full controller remains at 11.98% graph changes and 2.84% outage.

## SCA validation

The independent numerical diagnostic evaluates 465 directed-pair attempts and obtains 320 feasible cases. The feasible cases require 3.92 iterations on average, 3 at the median, and 10 at the 95th percentile. The stopping tolerance is reached within the 16-iteration cap in 99.06% of cases.

The JIT kernel agrees with the slower reference Python SCA implementation to a mean absolute utility difference of `8.60e-08` and a maximum of `5.50e-07`. After JIT warm-up, a complete 28-pair, two-direction SCA table takes 0.600 ms at the median and 0.846 ms at the 95th percentile over 240 measured states. Against an independent 2,001-point dense scan on 120 feasible cases, the mean, 95th-percentile, and maximum relative gaps are 0.0022%, 0.0068%, and 0.0553%.

These dense scans are validation only. They do not generate the paper's network results.

## Baselines

- **Direct-SLM** executes the top-ranked directed SLM graph every slot without triggering, ranked candidate screening, or repair.
- **Attn-SIC** uses a two-layer user-attention encoder to choose one of 105 matchings. The shared SCA table supplies its best SIC direction and continuous allocation.
- **Fitted-Q** predicts the values of all 105 matchings and applies the same SCA stage to its selected action.
- **CDP-SCA** pairs the weakest remaining user with the strongest and applies the shared SCA solver.
- **Random-SCA** samples a perfect matching and applies the shared SCA solver.
- **OMA-SWIPT** provides half-slot service with equal resource-block power and identical rate, energy, and per-user outage accounting.
- **Exhaustive-SCA** evaluates all 105 matchings with the same pair table. It is a non-deployable reference.

Attn-SIC and Fitted-Q are system-matched adaptations that reproduce the algorithmic roles needed by this network model. They are not presented as verbatim executions of repositories designed for a different system.

## Evaluation protocol

The random seed is `20260807`.

- Dataset generation: 3,000 states
- Train, validation, test split: 2,100 / 450 / 450
- Training: 15 epochs, batch size 128
- Static sweep: 100 common states per point
- Default dynamic run: 6 seeds x 160 slots
- Shock sweep: 5 points, each 6 seeds x 160 slots
- Mobility sweep: 5 points, each 6 seeds x 160 slots
- SCA maximum iterations: 16
- SCA power tolerance: `1e-5`
- SCA objective tolerance: `1e-4`
- Candidate budget: top 5

The recorded execution environment exposes five CPU vCPUs and 5.9 GiB RAM. No GPU is used.

## Repository map

- `src/scope_core.py`: NOMA-SWIPT model, EH inversion, fixed-direction SCA, graph scoring, trigger, and repair
- `src/models.py`: structured SLM, attention baseline, and fitted-Q baseline
- `src/generate_dataset.py`: exhaustive matching labels using SCA pair tables
- `src/train_models.py`: planner training and held-out evaluation
- `src/run_benchmarks.py`: static, default dynamic, shock, mobility, and latency experiments
- `src/run_sca_diagnostics.py`: solver convergence and dense-scan validation
- `src/prepare_plot_data.py`: aggregation of raw dynamic sweep records
- `src/plot_results.py`: seven separate title-free publication plots with legends
- `src/generate_report_artifacts.py`: LaTeX Tables I-III and machine-readable summaries
- `matlab/plot_scope_noma_results.m`: MATLAB R2021b-compatible reproduction of the seven figures
- `results/`: raw and aggregated numerical outputs
- `models/`: supplied trained CPU weights and training metadata
- `tables/`: LaTeX and CSV versions of the reported tables

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## Reproduce from supplied data and weights

```bash
./run_quick.sh
```

For the complete evaluation:

```bash
python src/run_benchmarks.py
python src/prepare_plot_data.py
python src/run_sca_diagnostics.py
python src/run_ablation.py
python src/plot_results.py
python src/generate_report_artifacts.py
```

## Retrain and rerun

```bash
./run_full.sh
```

The full script regenerates 3,000 SCA-labelled states, trains for 15 epochs, executes the full benchmark, runs the SCA diagnostics, and rebuilds the figures and tables.

## Authorship and baselines

Simulator, SCA kernel, SLM planner, benchmarks, and the CSI extension (`src/csi.py`, seed-paired aggregation, sweeps) are maintained in this repository. Comparison methods (Direct-SLM, Attn-SIC, Fitted-Q, CDP-SCA, Random-SCA, OMA-SWIPT, Exhaustive-SCA) are **reimplemented** for the same 8-user four-RB SWIPT-NOMA model; see `bib/references.bib` for related work. They are not vendored third-party repositories.

## Imperfect / delayed CSI extension

Planners observe noisy and optionally delayed CSI (`csi_error_std_db`, `csi_staleness_slots` in `SimConfig`). The SCA stage and outage accounting use the true channel state. Raw slot records are written to `results/sweep_csi_*_raw.csv`. Seed-paired **mean ± std** summaries go to `results/plot_csi_error.csv` and `results/plot_csi_staleness.csv`. Figures 8–9 are produced when those CSVs exist.

Quick CSI pipeline (trains `models/scope_slm_csi.pt` if missing, then sweeps):

```bash
./run_csi_quick.sh
```

Paper-scale CSI:

```bash
./run_csi_full.sh
```

Manual flags on `run_benchmarks.py`: `--with-csi`, `--with-sic-eh`, `--with-hetero`, `--skip-retrain`.

## MATLAB publication figures

Run:

```matlab
run('matlab/plot_scope_noma_results.m')
```

The MATLAB script reads the exact CSV files under `results/` and writes seven independent 600 dpi PNG files and seven vector PDF files under `figures_matlab_separate/`. Every figure contains its own legend. No plot has an in-plot title.

The vector PDFs under `figures/` were rendered with matplotlib from the CSVs in `results/`. The MATLAB script reads the same CSVs and does not alter stored metrics.
