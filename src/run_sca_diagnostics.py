from __future__ import annotations
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd

from scope_core import (
    SimConfig, sample_static_state, solve_pair, pair_tables,
    largest_feasible_rho, _actual_feasible_power_interval,
    _actual_pair_rates, _pair_information_utility,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'


def dense_reference(u, v, orientation, ch, r, e, cfg, points=2001):
    first, decoder = (u, v) if orientation == 0 else (v, u)
    P = cfg.pair_power
    rf = largest_feasible_rho(float(ch[first]), P, float(e[first]), cfg)
    rd = largest_feasible_rho(float(ch[decoder]), P, float(e[decoder]), cfg)
    if rf is None or rd is None:
        return None
    lo, hi = _actual_feasible_power_interval(
        P, float(ch[first]), float(ch[decoder]), rf, rd,
        float(r[first]), float(r[decoder]), cfg,
    )
    if lo > hi:
        return None
    xs = np.linspace(lo, hi, points)
    vals = np.empty(points, dtype=float)
    for i, p in enumerate(xs):
        rr = _actual_pair_rates(float(p), P, float(ch[first]), float(ch[decoder]), rf, rd, cfg)
        vals[i] = _pair_information_utility(rr[0], rr[1], cfg)
    return float(vals.max())


def main():
    cfg = SimConfig()
    rng = np.random.default_rng(cfg.random_seed + 909)
    traces = []
    jit_abs_diff = []
    dense_rel_gap = []
    iterations = []
    converged = []
    feasible_count = 0
    attempted = 0

    while feasible_count < 320 and attempted < 1000:
        attempted += 1
        ch, r, e = sample_static_state(rng, cfg)
        u, v = sorted(rng.choice(cfg.users, size=2, replace=False).tolist())
        orientation = int(rng.integers(0, 2))
        s = solve_pair(u, v, ch, r, e, cfg, orientation)
        if not s.feasible or not s.objective_trace:
            continue
        feasible_count += 1
        iterations.append(s.sca_iterations)
        converged.append(float(s.sca_converged))
        final = s.objective_trace[-1]
        padded = list(s.objective_trace) + [final] * (cfg.sca_max_iter - len(s.objective_trace))
        gap = [(final - x) / max(abs(final), 1e-9) for x in padded[:cfg.sca_max_iter]]
        traces.append(gap)

        _, dtab = pair_tables(ch, r, e, cfg)
        sj = dtab[((u, v), orientation)]
        jit_abs_diff.append(abs(s.utility - sj.utility))

        if len(dense_rel_gap) < 120:
            ref = dense_reference(u, v, orientation, ch, r, e, cfg)
            if ref is not None:
                dense_rel_gap.append(max(0.0, (ref - s.utility) / max(abs(ref), 1e-9)))

    A = np.asarray(traces)
    conv = pd.DataFrame({
        'iteration': np.arange(1, cfg.sca_max_iter + 1),
        'mean_relative_gap': A.mean(axis=0),
        'p95_relative_gap': np.quantile(A, 0.95, axis=0),
    })
    conv.to_csv(OUT / 'sca_convergence.csv', index=False)

    # Warm the JIT kernel, then time complete 28-pair, two-direction tables.
    ch_w, r_w, e_w = sample_static_state(rng, cfg)
    pair_tables(ch_w, r_w, e_w, cfg)
    pair_table_times = []
    for _ in range(240):
        ch_t, r_t, e_t = sample_static_state(rng, cfg)
        t0 = time.perf_counter()
        pair_tables(ch_t, r_t, e_t, cfg)
        pair_table_times.append((time.perf_counter() - t0) * 1e3)

    metrics = {
        'attempted_orientation_cases': attempted,
        'feasible_orientation_cases': feasible_count,
        'mean_sca_iterations': float(np.mean(iterations)),
        'median_sca_iterations': float(np.median(iterations)),
        'p95_sca_iterations': float(np.quantile(iterations, 0.95)),
        'converged_within_tolerance_fraction': float(np.mean(converged)),
        'mean_abs_jit_vs_reference_utility_diff': float(np.mean(jit_abs_diff)),
        'max_abs_jit_vs_reference_utility_diff': float(np.max(jit_abs_diff)),
        'pair_table_timing_states': len(pair_table_times),
        'median_pair_table_ms': float(np.median(pair_table_times)),
        'p95_pair_table_ms': float(np.quantile(pair_table_times, 0.95)),
        'dense_scan_cases': len(dense_rel_gap),
        'mean_relative_gap_to_2001_point_dense_scan': float(np.mean(dense_rel_gap)),
        'p95_relative_gap_to_2001_point_dense_scan': float(np.quantile(dense_rel_gap, 0.95)),
        'max_relative_gap_to_2001_point_dense_scan': float(np.max(dense_rel_gap)),
    }
    pd.DataFrame(list(metrics.items()), columns=['metric','value']).to_csv(OUT / 'sca_solver_validation.csv', index=False)
    (OUT / 'sca_solver_validation.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
