from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch

from scope_core import (
    SimConfig, sample_static_state, evolve_channels, pair_tables,
    evaluate_matching, trigger_required,
    random_matching_id,
)
from run_benchmarks import Planners, matching_lookup, rank_graph_to_actual, select_scope, canonical_state

ROOT = Path(__file__).resolve().parents[1]


def select_without_repair(candidate_graphs, ch, r, e, cfg, prev_matching, dtab):
    sols = [
        evaluate_matching(mid, ch, r, e, cfg, prev_matching,
                          forced_orientations=ori, precomputed_directional=dtab)
        for mid, ori in candidate_graphs
    ]
    feasible = [s for s in sols if s.feasible]
    return max(feasible, key=lambda x: x.utility) if feasible else max(sols, key=lambda x: x.utility)


def run(seeds=6, slots=160):
    torch.set_num_threads(1)
    cfg = SimConfig()
    planners = Planners(cfg, ROOT / 'models')
    lookup = matching_lookup(cfg)
    names = ['Full SCOPE', 'No trigger', 'No repair', 'Top-1 only']
    rows = []

    for seed_index in range(seeds):
        seed = cfg.random_seed + 1000 + seed_index
        rng = np.random.default_rng(seed)
        channels, r_min, e_min = sample_static_state(rng, cfg)
        previous_channels = channels.copy()
        state = {m: {'mid': None, 'matching': None, 'solution': None} for m in names}

        for t in range(slots):
            if t > 0:
                channels = evolve_channels(channels, rng, cfg, shock_probability=0.04)
            ptab, dtab = pair_tables(channels, r_min, e_min, cfg)
            order, chs, rs, es = canonical_state(channels, r_min, e_min)

            invoke = {}
            current = {}
            for name in names:
                st = state[name]
                if st['mid'] is None:
                    invoke[name] = True
                    current[name] = None
                elif name == 'No trigger':
                    invoke[name] = True
                    current[name] = None
                else:
                    cur = evaluate_matching(
                        st['mid'], channels, r_min, e_min, cfg, st['matching'],
                        forced_orientations=st['solution'].orientations,
                        precomputed_directional=dtab,
                    )
                    current[name] = cur
                    invoke[name] = trigger_required(previous_channels, channels, cur, cfg)

            ranked = planners.slm_rank(chs, rs, es, cfg.top_m) if any(invoke.values()) else []
            candidates = [rank_graph_to_actual(mid, ori, order, cfg, lookup) for mid, ori in ranked]

            for name in names:
                st = state[name]
                repaired = False
                if not invoke[name]:
                    sol = current[name]
                elif name == 'No repair':
                    sol = select_without_repair(candidates, channels, r_min, e_min, cfg, st['matching'], dtab)
                elif name == 'Top-1 only':
                    sol, repaired = select_scope(candidates[:1], channels, r_min, e_min, cfg,
                                                 st['matching'], ptab, dtab)
                else:
                    sol, repaired = select_scope(candidates, channels, r_min, e_min, cfg,
                                                 st['matching'], ptab, dtab)
                changed = st['mid'] is not None and sol.matching_id != st['mid']
                rows.append({
                    'variant': name, 'seed': seed, 'slot': t,
                    'utility': sol.utility, 'sum_rate': sol.rate_sum,
                    'harvested_energy': sol.energy_sum, 'outage': sol.outage_fraction,
                    'reconfigured': float(changed), 'invoked': float(invoke[name]),
                    'repaired': float(repaired),
                })
                st.update(mid=sol.matching_id, matching=sol.matching, solution=sol)

            # The main benchmark consumes one random-matching draw per slot. Keep
            # the random stream aligned so the channel trajectory is identical.
            random_matching_id(rng, cfg)
            previous_channels = channels.copy()

    raw = pd.DataFrame(rows)
    raw.to_csv(ROOT / 'results' / 'ablation_raw.csv', index=False)
    agg = raw.groupby('variant', as_index=False).agg(
        utility=('utility','mean'), sum_rate=('sum_rate','mean'),
        harvested_energy=('harvested_energy','mean'), outage=('outage','mean'),
        reconfiguration_rate=('reconfigured','mean'), invocation_rate=('invoked','mean'),
        repair_rate=('repaired','mean'),
    )
    agg.to_csv(ROOT / 'results' / 'ablation_summary.csv', index=False)
    print(agg.to_string(index=False))

    # Exact replay check for the full controller, apart from raw row ordering.
    ref = pd.read_csv(ROOT / 'results' / 'dynamic_default_raw.csv')
    ref = ref[ref.method == 'SCOPE-NOMA'].sort_values(['seed','slot']).reset_index(drop=True)
    full = raw[raw.variant == 'Full SCOPE'].sort_values(['seed','slot']).reset_index(drop=True)
    if len(ref) == len(full):
        delta = np.max(np.abs(ref.utility.to_numpy() - full.utility.to_numpy()))
        print(f'max replay utility difference: {delta:.3e}')
    return agg


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    run(seeds=3 if args.quick else 6, slots=80 if args.quick else 160)
