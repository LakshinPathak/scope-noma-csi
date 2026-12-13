from pathlib import Path
import pandas as pd

from aggregate_stats import aggregate_sweep

ROOT = Path(__file__).resolve().parents[1]
base = ROOT / 'results'


def _shock_mobility_plot(raw_path: Path, x_col: str, out_path: Path) -> None:
    d = pd.read_csv(raw_path)
    if 'seed' in d.columns:
        summary = aggregate_sweep(d, x_col)
        rows = []
        for _, r in summary.iterrows():
            row = {
                x_col: r[x_col],
                'method': r['method'],
                'utility': r.get('utility_mean', r.get('utility')),
                'outage': r.get('outage_mean', r.get('outage')),
                'sum_rate': r.get('sum_rate_mean', r.get('sum_rate')),
                'harvested_energy': r.get('harvested_energy_mean', r.get('harvested_energy')),
                'reconfiguration_rate': r.get('reconfigured_mean', r.get('reconfigured')),
                'invocation_rate': r.get('invoked_mean', r.get('invoked')),
                'utility_std': r.get('utility_std'),
                'outage_std': r.get('outage_std'),
            }
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
    else:
        shock = d.groupby([x_col, 'method'], as_index=False).agg(
            utility=('utility', 'mean'), outage=('outage', 'mean'),
            sum_rate=('sum_rate', 'mean'), harvested_energy=('harvested_energy', 'mean'),
            reconfiguration_rate=('reconfigured', 'mean'), invocation_rate=('invoked', 'mean'),
        )
        shock.to_csv(out_path, index=False)


if (base / 'sweep_shock_raw.csv').exists():
    _shock_mobility_plot(base / 'sweep_shock_raw.csv', 'shock_probability', base / 'plot_shock.csv')
if (base / 'sweep_mobility_raw.csv').exists():
    _shock_mobility_plot(base / 'sweep_mobility_raw.csv', 'ar_coefficient', base / 'plot_mobility.csv')

# Latency table in long form.
if (base / 'aggregate_performance.csv').exists():
    a = pd.read_csv(base / 'aggregate_performance.csv')
    lat = a[['method', 'median_latency_ms', 'p95_latency_ms']].copy()
    lat.to_csv(base / 'plot_latency.csv', index=False)

# CSI plot CSVs are written by run_benchmarks; refresh if raw exists without plot files.
for raw, xcol, plot in (
    ('sweep_csi_error_raw.csv', 'csi_error_std_db', 'plot_csi_error.csv'),
    ('sweep_csi_staleness_raw.csv', 'csi_staleness_slots', 'plot_csi_staleness.csv'),
):
    raw_p, plot_p = base / raw, base / plot
    if raw_p.exists() and not plot_p.exists():
        _shock_mobility_plot(raw_p, xcol, plot_p)