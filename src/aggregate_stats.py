"""Seed-paired aggregation: mean and std across independent runs."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import pandas as pd

METRIC_COLS = (
    'utility', 'sum_rate', 'harvested_energy', 'outage',
    'reconfigured', 'invoked', 'repaired',
)

RETENTION_ORACLE = 'Exhaustive-SCA'


def per_seed_means(df: pd.DataFrame, x_col: str) -> pd.DataFrame:
    """Average slot-level metrics within each (x, method, seed)."""
    cols = {c: (c, 'mean') for c in METRIC_COLS if c in df.columns}
    if 'latency_ms' in df.columns:
        cols['latency_ms'] = ('latency_ms', 'median')
    return df.groupby([x_col, 'method', 'seed'], as_index=False).agg(**cols)


def add_utility_retention(per_seed: pd.DataFrame, x_col: str) -> pd.DataFrame:
    rows = []
    for (xval, seed), block in per_seed.groupby([x_col, 'seed']):
        oracle = block[block.method == RETENTION_ORACLE]
        if oracle.empty:
            o_u = float('nan')
        else:
            o_u = float(oracle['utility'].iloc[0])
        for _, row in block.iterrows():
            r = row.to_dict()
            if o_u and o_u > 0 and row['method'] != RETENTION_ORACLE:
                r['utility_retention'] = float(row['utility']) / o_u
            elif row['method'] == RETENTION_ORACLE:
                r['utility_retention'] = 1.0
            else:
                r['utility_retention'] = float('nan')
            rows.append(r)
    return pd.DataFrame(rows)


def summarize_mean_std(per_seed: pd.DataFrame, x_col: str) -> pd.DataFrame:
    value_cols = [c for c in per_seed.columns if c not in (x_col, 'method', 'seed')]
    parts = []
    for col in value_cols:
        g = per_seed.groupby([x_col, 'method'], as_index=False)[col].agg(['mean', 'std'])
        g.columns = [x_col, 'method', f'{col}_mean', f'{col}_std']
        g[f'{col}_std'] = g[f'{col}_std'].fillna(0.0)
        parts.append(g)
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=[x_col, 'method'], how='outer')
    return out


def aggregate_sweep(df: pd.DataFrame, x_col: str) -> pd.DataFrame:
    per_seed = per_seed_means(df, x_col)
    per_seed = add_utility_retention(per_seed, x_col)
    return summarize_mean_std(per_seed, x_col)


def aggregate_default_dynamic(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['_x'] = 0
    summary = aggregate_sweep(df, '_x')
    return summary.drop(columns=['_x'])


def write_plot_csv(summary: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(path, index=False)


def summarize_to_latex_table(
    summary: pd.DataFrame,
    x_col: str,
    x_value,
    methods: Sequence[str],
    path: Path,
) -> None:
    """Write mean ± std rows for one sweep point."""
    rows: List[dict] = []
    block = summary[summary[x_col] == x_value]
    for method in methods:
        z = block[block.method == method]
        if z.empty:
            continue
        row = {'method': method}
        for base in ('utility', 'outage', 'utility_retention', 'reconfigured'):
            mcol, scol = f'{base}_mean', f'{base}_std'
            if mcol in z.columns:
                row[base] = f"{float(z[mcol].iloc[0]):.4f} ± {float(z[scol].iloc[0]):.4f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)