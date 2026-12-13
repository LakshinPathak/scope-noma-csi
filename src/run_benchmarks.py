from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from aggregate_stats import aggregate_default_dynamic, aggregate_sweep, summarize_to_latex_table, write_plot_csv
from csi import channel_history_deque, planner_channels
from scope_core import (
    GraphSolution, Matching, SimConfig, cached_matchings, channel_disparity_matching,
    evaluate_matching, evolve_channels, graph_distance, oma_solution, pair_table,
    pair_tables, random_matching_id, sample_static_state, trigger_required,
)
from models import (
    FittedQPlanner, MATCH_BASE, TinyStructuredSLM, UserAttentionPlanner,
    continuous_features, encode_prefix, parameter_count,
)

METHODS = [
    'SCOPE-NOMA', 'Direct-SLM', 'Attn-SIC', 'Fitted-Q',
    'CDP-SCA', 'Random-SCA', 'OMA-SWIPT', 'Exhaustive-SCA'
]
CSI_EXTRA_METHODS = ['SCOPE-NOMA-retrain', 'CDP-SCA-oracle']


def matching_lookup(cfg: SimConfig) -> Dict[Matching, int]:
    return {m: i for i, m in enumerate(cached_matchings(cfg.users))}


def canonical_state(channels, r_min, e_min):
    order = np.argsort(channels)
    return order, channels[order], r_min[order], e_min[order]


def rank_graph_to_actual(
    mid: int,
    rank_orientations: Sequence[int],
    order: np.ndarray,
    cfg: SimConfig,
    lookup: Dict[Matching, int],
) -> Tuple[int, Tuple[int, ...]]:
    """Map a directed rank-space SIC graph to physical user identifiers."""
    rank_matching = cached_matchings(cfg.users)[int(mid)]
    orientation_by_pair: Dict[Tuple[int, int], int] = {}
    pairs = []
    if len(rank_orientations) != len(rank_matching):
        raise ValueError('One SIC-orientation bit is required for each NOMA pair.')
    for (a, b), rank_ori in zip(rank_matching, rank_orientations):
        actual_a, actual_b = int(order[a]), int(order[b])
        if int(rank_ori) == 0:
            first_user, decoder = actual_a, actual_b
        else:
            first_user, decoder = actual_b, actual_a
        pair = (min(actual_a, actual_b), max(actual_a, actual_b))
        orientation_by_pair[pair] = 0 if first_user == pair[0] and decoder == pair[1] else 1
        pairs.append(pair)
    actual = tuple(sorted(pairs))
    orientations = tuple(orientation_by_pair[pair] for pair in actual)
    return lookup[actual], orientations


def rank_mid_to_actual(mid: int, order: np.ndarray, cfg: SimConfig, lookup: Dict[Matching, int]) -> int:
    weak_to_strong = (0,) * cfg.resource_blocks
    return rank_graph_to_actual(mid, weak_to_strong, order, cfg, lookup)[0]


class Planners:
    def __init__(
        self,
        cfg: SimConfig,
        model_dir: Path,
        device: str = 'cpu',
        slm_filename: str = 'scope_slm.pt',
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.slm = TinyStructuredSLM().to(self.device)
        self.attn = UserAttentionPlanner(cfg).to(self.device)
        input_dim = cfg.users * 3 + len(cached_matchings(cfg.users))
        self.qnet = FittedQPlanner(input_dim, len(cached_matchings(cfg.users))).to(self.device)
        self.slm.load_state_dict(torch.load(model_dir / slm_filename, map_location=self.device))
        self.attn.load_state_dict(torch.load(model_dir / 'attn_sic.pt', map_location=self.device))
        self.qnet.load_state_dict(torch.load(model_dir / 'fitted_q.pt', map_location=self.device))
        self.slm.eval(); self.attn.eval(); self.qnet.eval()

    @torch.no_grad()
    def slm_rank(self, channels, r_min, e_min, top_m: int) -> List[Tuple[int, Tuple[int, ...]]]:
        prefix = encode_prefix(channels, r_min, e_min, -1, self.cfg)
        ranked = self.slm.rank_graphs(
            prefix, top_m, len(cached_matchings(self.cfg.users)),
            self.cfg.resource_blocks, self.device,
        )
        return [(mid, orientations) for mid, orientations, _ in ranked]

    @torch.no_grad()
    def attn_pred(self, channels, r_min, e_min) -> int:
        users = np.stack([
            np.clip((np.log(np.maximum(channels, 1e-6)) + 4.0) / 8.0, 0.0, 1.0),
            (r_min - 0.35) / 0.45,
            (e_min - 0.08) / 0.12,
        ], axis=1).astype(np.float32)
        x = torch.tensor(users, dtype=torch.float32, device=self.device)[None, :, :]
        prev = torch.zeros(1, dtype=torch.long, device=self.device)
        return int(self.attn(x, prev).argmax(dim=1).item())

    @torch.no_grad()
    def q_pred(self, channels, r_min, e_min) -> int:
        feat = continuous_features(channels, r_min, e_min, -1, self.cfg)
        x = torch.tensor(feat, dtype=torch.float32, device=self.device)[None, :]
        return int(self.qnet(x).argmax(dim=1).item())


def select_exhaustive(ch, r, e, cfg, prev_matching, ptab):
    best = None
    for mid in range(len(cached_matchings(cfg.users))):
        sol = evaluate_matching(mid, ch, r, e, cfg, prev_matching, precomputed=ptab)
        if best is None or sol.utility > best.utility:
            best = sol
    return best


def select_scope(candidate_graphs, ch, r, e, cfg, prev_matching, ptab, dtab):
    # Candidate directions are enforced. This makes the SLM output a directed
    # SIC graph rather than an undirected pairing proposal.
    sols = [
        evaluate_matching(mid, ch, r, e, cfg, prev_matching,
                          forced_orientations=orientations, precomputed_directional=dtab)
        for mid, orientations in candidate_graphs
    ]
    feasible = [s for s in sols if s.feasible]
    if feasible:
        return max(feasible, key=lambda x: x.utility), False
    seed_id = max(sols, key=lambda x: x.utility).matching_id
    repaired = []
    for mid, matching in enumerate(cached_matchings(cfg.users)):
        if graph_distance(cached_matchings(cfg.users)[seed_id], matching) <= 2:
            sol = evaluate_matching(mid, ch, r, e, cfg, prev_matching, precomputed=ptab)
            # Prefer the smallest graph edit before utility tie-breaking.
            sol.utility -= 0.25 * graph_distance(cached_matchings(cfg.users)[seed_id], matching)
            repaired.append(sol)
    feasible_repaired = [s for s in repaired if s.feasible]
    if feasible_repaired:
        return max(feasible_repaired, key=lambda x: x.utility), True
    return max(repaired, key=lambda x: x.utility), True


def record_row(rows, scenario, x_name, x_value, seed, slot, method, sol, latency_ms,
               reconfigured, invoked, repaired):
    rows.append({
        'scenario': scenario, x_name: x_value, 'seed': seed, 'slot': slot,
        'method': method, 'utility': sol.utility, 'sum_rate': sol.rate_sum,
        'harvested_energy': sol.energy_sum, 'outage': sol.outage_fraction,
        'min_rate_margin': sol.min_rate_margin, 'min_energy_margin': sol.min_energy_margin,
        'latency_ms': latency_ms, 'reconfigured': float(reconfigured),
        'invoked': float(invoked), 'repaired': float(repaired),
        'mean_sca_iterations': float(np.mean([p.sca_iterations for p in sol.pair_solutions])) if sol.pair_solutions else 0.0,
        'max_sca_iterations': float(max([p.sca_iterations for p in sol.pair_solutions], default=0)),
        'sca_converged_fraction': float(np.mean([p.sca_converged for p in sol.pair_solutions])) if sol.pair_solutions else 1.0,
    })


def evaluate_static_state(ch, r, e, cfg, planners, rng, lookup):
    ptab, dtab = pair_tables(ch, r, e, cfg)
    order, chs, rs, es = canonical_state(ch, r, e)
    rank_graphs = planners.slm_rank(chs, rs, es, cfg.top_m)
    actual_graphs = [rank_graph_to_actual(mid, ori, order, cfg, lookup) for mid, ori in rank_graphs]
    results = {}
    results['SCOPE-NOMA'], _ = select_scope(actual_graphs, ch, r, e, cfg, None, ptab, dtab)
    direct_mid, direct_orientations = actual_graphs[0]
    results['Direct-SLM'] = evaluate_matching(
        direct_mid, ch, r, e, cfg, None,
        forced_orientations=direct_orientations, precomputed_directional=dtab,
    )
    amid = rank_mid_to_actual(planners.attn_pred(chs, rs, es), order, cfg, lookup)
    qmid = rank_mid_to_actual(planners.q_pred(chs, rs, es), order, cfg, lookup)
    results['Attn-SIC'] = evaluate_matching(amid, ch, r, e, cfg, None, precomputed=ptab)
    results['Fitted-Q'] = evaluate_matching(qmid, ch, r, e, cfg, None, precomputed=ptab)
    results['CDP-SCA'] = evaluate_matching(channel_disparity_matching(ch, cfg), ch, r, e, cfg, None, precomputed=ptab)
    results['Random-SCA'] = evaluate_matching(random_matching_id(rng, cfg), ch, r, e, cfg, None, precomputed=ptab)
    results['OMA-SWIPT'] = oma_solution(ch, r, e, cfg)
    results['Exhaustive-SCA'] = select_exhaustive(ch, r, e, cfg, None, ptab)
    return results


def run_static_sweeps(cfg, planners, outdir, samples=160):
    rng = np.random.default_rng(cfg.random_seed + 77)
    lookup = matching_lookup(cfg)
    specs = [
        ('power', 'total_power', [8.0, 10.0, 12.0, 14.0, 16.0]),
        ('energy', 'energy_scale', [0.70, 0.85, 1.00, 1.15, 1.30]),
        ('sic', 'residual_sic', [0.00, 0.03, 0.06, 0.09, 0.12]),
    ]
    rows = []
    # Common states are reused across x values to reduce Monte Carlo variance.
    base_states = [sample_static_state(rng, cfg) for _ in range(samples)]
    for scenario, x_name, values in specs:
        for x in values:
            local_cfg = replace(cfg, total_power=float(x)) if scenario == 'power' else (
                replace(cfg, residual_sic=float(x)) if scenario == 'sic' else cfg
            )
            for idx, (ch, r, e) in enumerate(base_states):
                e_use = np.minimum(e * float(x), 0.65) if scenario == 'energy' else e
                results = evaluate_static_state(ch, r, e_use, local_cfg, planners, rng, lookup)
                for method, sol in results.items():
                    record_row(rows, scenario, x_name, x, 0, idx, method, sol, 0.0, False, method in ('SCOPE-NOMA','Direct-SLM','Attn-SIC','Fitted-Q'), False)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / 'static_sweeps_raw.csv', index=False)
    agg = df.groupby(['scenario', df.columns[1], 'method'], as_index=False).agg(
        utility=('utility','mean'), sum_rate=('sum_rate','mean'),
        harvested_energy=('harvested_energy','mean'), outage=('outage','mean')
    )
    # Grouping with a varying second column is awkward. Write scenario-specific clean CSVs.
    for scenario, x_name, _ in specs:
        d = df[df.scenario == scenario].groupby([x_name,'method'], as_index=False).agg(
            utility=('utility','mean'), sum_rate=('sum_rate','mean'),
            harvested_energy=('harvested_energy','mean'), outage=('outage','mean')
        )
        d.to_csv(outdir / f'sweep_{scenario}.csv', index=False)
    return df


def _dynamic_method_names(planners_retrain: Optional[Planners], include_cdp_oracle: bool) -> List[str]:
    names = list(METHODS)
    if planners_retrain is not None:
        names.append('SCOPE-NOMA-retrain')
    if include_cdp_oracle:
        names.append('CDP-SCA-oracle')
    return names


def run_scope_slot(
    planners: Planners,
    method_label: str,
    channels,
    channels_hat,
    r_min,
    e_min,
    cfg,
    state,
    lookup,
    ptab,
    dtab,
    previous_channels,
    order_hat,
    chs_hat,
    rs_hat,
    es_hat,
):
    current_mid = state[method_label]['mid']
    current_sol = None
    invoked = current_mid is None
    if current_mid is not None:
        current_sol = evaluate_matching(
            current_mid, channels, r_min, e_min, cfg,
            state[method_label]['matching'],
            forced_orientations=state[method_label]['solution'].orientations,
            precomputed_directional=dtab,
        )
        invoked = trigger_required(previous_channels, channels, current_sol, cfg)
    t0 = time.perf_counter()
    repaired = False
    if invoked:
        rank_graphs = planners.slm_rank(chs_hat, rs_hat, es_hat, cfg.top_m)
        candidates = [rank_graph_to_actual(mid, ori, order_hat, cfg, lookup) for mid, ori in rank_graphs]
        scope_sol, repaired = select_scope(
            candidates, channels, r_min, e_min, cfg, state[method_label]['matching'], ptab, dtab,
        )
    else:
        scope_sol = current_sol
    lat = (time.perf_counter() - t0) * 1e3
    return scope_sol, lat, invoked, repaired, current_mid


def run_dynamic(
    cfg,
    planners,
    outdir,
    seeds=10,
    slots=220,
    shock_probability=0.04,
    scenario='default',
    x_name: str = 'shock_probability',
    x_value: Optional[float] = None,
    planners_retrain: Optional[Planners] = None,
    include_cdp_oracle: bool = False,
):
    if x_value is None:
        x_value = shock_probability
    lookup = matching_lookup(cfg)
    rows = []
    method_names = _dynamic_method_names(planners_retrain, include_cdp_oracle)
    for seed_index in range(seeds):
        seed = cfg.random_seed + 1000 + seed_index
        rng = np.random.default_rng(seed)
        channels, r_min, e_min = sample_static_state(rng, cfg)
        previous_channels = channels.copy()
        history = channel_history_deque(cfg)
        state = {m: {'mid': None, 'matching': None, 'solution': None} for m in method_names}

        for t in range(slots):
            if t > 0:
                channels = evolve_channels(channels, rng, cfg, shock_probability=shock_probability)
            history.append(channels.copy())
            channels_hat = planner_channels(history, rng, cfg)
            ptab, dtab = pair_tables(channels, r_min, e_min, cfg)
            order_hat, chs_hat, rs_hat, es_hat = canonical_state(channels_hat, r_min, e_min)

            # Exhaustive dynamic oracle.
            t0 = time.perf_counter()
            oracle = select_exhaustive(channels, r_min, e_min, cfg, state['Exhaustive-SCA']['matching'], ptab)
            lat = (time.perf_counter() - t0) * 1e3
            prev_mid = state['Exhaustive-SCA']['mid']
            record_row(rows, scenario, x_name, x_value, seed, t, 'Exhaustive-SCA', oracle, lat,
                       prev_mid is not None and oracle.matching_id != prev_mid, True, False)

            state['Exhaustive-SCA'].update(mid=oracle.matching_id, matching=oracle.matching, solution=oracle)

            scope_sol, lat, invoked, repaired, current_mid = run_scope_slot(
                planners, 'SCOPE-NOMA', channels, channels_hat, r_min, e_min, cfg, state, lookup,
                ptab, dtab, previous_channels, order_hat, chs_hat, rs_hat, es_hat,
            )
            record_row(rows, scenario, x_name, x_value, seed, t, 'SCOPE-NOMA', scope_sol, lat,
                       current_mid is not None and scope_sol.matching_id != current_mid, invoked, repaired)
            state['SCOPE-NOMA'].update(mid=scope_sol.matching_id, matching=scope_sol.matching, solution=scope_sol)

            if planners_retrain is not None:
                r_sol, r_lat, r_inv, r_rep, r_mid = run_scope_slot(
                    planners_retrain, 'SCOPE-NOMA-retrain', channels, channels_hat, r_min, e_min, cfg, state,
                    lookup, ptab, dtab, previous_channels, order_hat, chs_hat, rs_hat, es_hat,
                )
                record_row(rows, scenario, x_name, x_value, seed, t, 'SCOPE-NOMA-retrain', r_sol, r_lat,
                           r_mid is not None and r_sol.matching_id != r_mid, r_inv, r_rep)
                state['SCOPE-NOMA-retrain'].update(mid=r_sol.matching_id, matching=r_sol.matching, solution=r_sol)

            # Direct SLM, adapted attention, and fitted-Q policies all replan each slot.
            t0 = time.perf_counter()
            direct_rank, direct_rank_ori = planners.slm_rank(chs_hat, rs_hat, es_hat, 1)[0]
            direct_mid, direct_orientations = rank_graph_to_actual(direct_rank, direct_rank_ori, order_hat, cfg, lookup)
            direct = evaluate_matching(
                direct_mid, channels, r_min, e_min, cfg,
                state['Direct-SLM']['matching'],
                forced_orientations=direct_orientations, precomputed_directional=dtab,
            )
            lat = (time.perf_counter() - t0) * 1e3
            record_row(rows, scenario, x_name, x_value, seed, t, 'Direct-SLM', direct, lat,
                       state['Direct-SLM']['mid'] is not None and direct_mid != state['Direct-SLM']['mid'], True, False)
            state['Direct-SLM'].update(mid=direct_mid, matching=direct.matching, solution=direct)

            t0 = time.perf_counter()
            amid = rank_mid_to_actual(planners.attn_pred(chs_hat, rs_hat, es_hat), order_hat, cfg, lookup)
            attn = evaluate_matching(amid, channels, r_min, e_min, cfg, state['Attn-SIC']['matching'], precomputed=ptab)
            lat = (time.perf_counter() - t0) * 1e3
            record_row(rows, scenario, x_name, x_value, seed, t, 'Attn-SIC', attn, lat,
                       state['Attn-SIC']['mid'] is not None and amid != state['Attn-SIC']['mid'], True, False)
            state['Attn-SIC'].update(mid=amid, matching=attn.matching, solution=attn)

            t0 = time.perf_counter()
            qmid = rank_mid_to_actual(planners.q_pred(chs_hat, rs_hat, es_hat), order_hat, cfg, lookup)
            qsol = evaluate_matching(qmid, channels, r_min, e_min, cfg, state['Fitted-Q']['matching'], precomputed=ptab)
            lat = (time.perf_counter() - t0) * 1e3
            record_row(rows, scenario, x_name, x_value, seed, t, 'Fitted-Q', qsol, lat,
                       state['Fitted-Q']['mid'] is not None and qmid != state['Fitted-Q']['mid'], True, False)
            state['Fitted-Q'].update(mid=qmid, matching=qsol.matching, solution=qsol)

            # Analytical and random baselines.
            t0 = time.perf_counter()
            cmid = channel_disparity_matching(channels_hat, cfg)
            cdp = evaluate_matching(cmid, channels, r_min, e_min, cfg, state['CDP-SCA']['matching'], precomputed=ptab)
            lat = (time.perf_counter() - t0) * 1e3
            record_row(rows, scenario, x_name, x_value, seed, t, 'CDP-SCA', cdp, lat,
                       state['CDP-SCA']['mid'] is not None and cmid != state['CDP-SCA']['mid'], False, False)
            state['CDP-SCA'].update(mid=cmid, matching=cdp.matching, solution=cdp)

            if include_cdp_oracle:
                t0 = time.perf_counter()
                o_mid = channel_disparity_matching(channels_hat, cfg)
                o_sol = evaluate_matching(
                    o_mid, channels, r_min, e_min, cfg, state['CDP-SCA-oracle']['matching'], precomputed=ptab,
                )
                o_lat = (time.perf_counter() - t0) * 1e3
                record_row(rows, scenario, x_name, x_value, seed, t, 'CDP-SCA-oracle', o_sol, o_lat,
                           state['CDP-SCA-oracle']['mid'] is not None and o_mid != state['CDP-SCA-oracle']['mid'],
                           False, False)
                state['CDP-SCA-oracle'].update(mid=o_mid, matching=o_sol.matching, solution=o_sol)

            t0 = time.perf_counter()
            rmid = random_matching_id(rng, cfg)
            rnd = evaluate_matching(rmid, channels, r_min, e_min, cfg, state['Random-SCA']['matching'], precomputed=ptab)
            lat = (time.perf_counter() - t0) * 1e3
            record_row(rows, scenario, x_name, x_value, seed, t, 'Random-SCA', rnd, lat,
                       state['Random-SCA']['mid'] is not None and rmid != state['Random-SCA']['mid'], False, False)
            state['Random-SCA'].update(mid=rmid, matching=rnd.matching, solution=rnd)

            t0 = time.perf_counter()
            oma = oma_solution(channels, r_min, e_min, cfg)
            lat = (time.perf_counter() - t0) * 1e3
            record_row(rows, scenario, x_name, x_value, seed, t, 'OMA-SWIPT', oma, lat,
                       False, False, False)
            state['OMA-SWIPT'].update(mid=-1, matching=oma.matching, solution=oma)

            previous_channels = channels.copy()

    df = pd.DataFrame(rows)
    df.to_csv(outdir / f'dynamic_{scenario}_raw.csv', index=False)
    return df


def run_dynamic_sweeps(cfg, planners, outdir):
    shock_rows = []
    for p in [0.00, 0.03, 0.06, 0.09, 0.12]:
        d = run_dynamic(cfg, planners, outdir, seeds=6, slots=160, shock_probability=p, scenario=f'shock_{p:.2f}')
        shock_rows.append(d)
    pd.concat(shock_rows, ignore_index=True).to_csv(outdir / 'sweep_shock_raw.csv', index=False)

    mobility_rows = []
    for ar in [0.75, 0.82, 0.88, 0.94, 0.98]:
        local_cfg = replace(cfg, ar_coefficient=ar)
        d = run_dynamic(local_cfg, planners, outdir, seeds=6, slots=160, shock_probability=0.04, scenario=f'ar_{ar:.2f}')
        d['ar_coefficient'] = ar
        mobility_rows.append(d)
    pd.concat(mobility_rows, ignore_index=True).to_csv(outdir / 'sweep_mobility_raw.csv', index=False)


def run_csi_sweeps(
    cfg,
    planners,
    outdir,
    seeds: int,
    slots: int,
    planners_retrain: Optional[Planners] = None,
    quick_grid: bool = False,
):
    error_vals = [0.0, 0.05, 0.1, 0.2] if not quick_grid else [0.0, 0.1, 0.2]
    stale_vals = [0, 1, 2, 4] if not quick_grid else [0, 2, 4]
    default_sigma = 0.1

    err_rows = []
    for sigma in error_vals:
        local = replace(cfg, csi_error_std_db=float(sigma), csi_staleness_slots=0)
        d = run_dynamic(
            local, planners, outdir, seeds=seeds, slots=slots, shock_probability=0.04,
            scenario=f'csi_err_{sigma:.3f}', x_name='csi_error_std_db', x_value=float(sigma),
            planners_retrain=planners_retrain, include_cdp_oracle=True,
        )
        err_rows.append(d)
    err_df = pd.concat(err_rows, ignore_index=True)
    err_df.to_csv(outdir / 'sweep_csi_error_raw.csv', index=False)
    err_summary = aggregate_sweep(err_df, 'csi_error_std_db')
    write_plot_csv(err_summary, outdir / 'plot_csi_error.csv')

    stale_rows = []
    for tau in stale_vals:
        local = replace(cfg, csi_error_std_db=float(default_sigma), csi_staleness_slots=int(tau))
        d = run_dynamic(
            local, planners, outdir, seeds=seeds, slots=slots, shock_probability=0.04,
            scenario=f'csi_tau_{tau}', x_name='csi_staleness_slots', x_value=float(tau),
            planners_retrain=planners_retrain, include_cdp_oracle=True,
        )
        stale_rows.append(d)
    stale_df = pd.concat(stale_rows, ignore_index=True)
    stale_df.to_csv(outdir / 'sweep_csi_staleness_raw.csv', index=False)
    stale_summary = aggregate_sweep(stale_df, 'csi_staleness_slots')
    write_plot_csv(stale_summary, outdir / 'plot_csi_staleness.csv')

    table_methods = list(METHODS) + [m for m in CSI_EXTRA_METHODS if m in stale_summary.method.values]
    summarize_to_latex_table(
        stale_summary, 'csi_staleness_slots', float(2), table_methods, outdir / 'table_csi_summary.csv',
    )
    return err_df, stale_df


def run_sic_eh_parameter_sweeps(cfg, planners, outdir, seeds: int, slots: int, quick_grid: bool = False):
    """Dynamic sweeps over residual SIC and EH half-saturation with seed-paired stats."""
    sic_vals = [0.0, 0.03, 0.06, 0.09, 0.12] if not quick_grid else [0.0, 0.06, 0.12]
    eh_vals = [0.95, 1.25, 1.55] if not quick_grid else [0.95, 1.55]

    sic_rows = []
    for sic in sic_vals:
        local = replace(cfg, residual_sic=float(sic))
        d = run_dynamic(
            local, planners, outdir, seeds=seeds, slots=slots, shock_probability=0.04,
            scenario=f'sic_{sic:.3f}', x_name='residual_sic', x_value=float(sic),
        )
        sic_rows.append(d)
    sic_df = pd.concat(sic_rows, ignore_index=True)
    sic_df.to_csv(outdir / 'sweep_residual_sic_dynamic_raw.csv', index=False)
    write_plot_csv(aggregate_sweep(sic_df, 'residual_sic'), outdir / 'plot_residual_sic_dynamic.csv')

    eh_rows = []
    for eh in eh_vals:
        local = replace(cfg, eh_half_sat=float(eh))
        d = run_dynamic(
            local, planners, outdir, seeds=seeds, slots=slots, shock_probability=0.04,
            scenario=f'eh_{eh:.3f}', x_name='eh_half_sat', x_value=float(eh),
        )
        eh_rows.append(d)
    eh_df = pd.concat(eh_rows, ignore_index=True)
    eh_df.to_csv(outdir / 'sweep_eh_half_sat_dynamic_raw.csv', index=False)
    write_plot_csv(aggregate_sweep(eh_df, 'eh_half_sat'), outdir / 'plot_eh_half_sat_dynamic.csv')
    return sic_df, eh_df


def sample_eh_half_sat_users(rng: np.random.Generator, cfg: SimConfig) -> Tuple[float, ...]:
    choices = np.array([0.95, 1.25, 1.55], dtype=np.float64)
    picked = rng.choice(choices, size=cfg.users, replace=True)
    return tuple(float(x) for x in picked)


def run_hetero_swipt_sweep(cfg, planners, outdir, seeds: int, slots: int):
    rows = []
    for seed_index in range(seeds):
        seed = cfg.random_seed + 2000 + seed_index
        rng = np.random.default_rng(seed)
        channels, r_min, e_min = sample_static_state(rng, cfg)
        eh_users = sample_eh_half_sat_users(rng, cfg)
        local = replace(cfg, eh_half_sat_users=eh_users)
        df = run_dynamic(
            local, planners, outdir, seeds=1, slots=slots, shock_probability=0.04,
            scenario=f'hetero_seed_{seed}', x_name='hetero_eh', x_value=1.0,
        )
        rows.append(df)
    hetero_df = pd.concat(rows, ignore_index=True)
    hetero_df.to_csv(outdir / 'sweep_hetero_swipt_raw.csv', index=False)
    write_plot_csv(aggregate_sweep(hetero_df, 'hetero_eh'), outdir / 'plot_hetero_swipt.csv')
    return hetero_df


def compute_topk_accuracy(data_path: Path, planners: Planners, cfg: SimConfig, max_samples=None):
    """Ranked graph recall on the held-out test partition used in training."""
    d = np.load(data_path)
    n = len(d['labels'])
    n_val = max(1, int(0.15 * n))
    n_test = max(1, int(0.15 * n))
    n_train = n - n_val - n_test
    generator = torch.Generator().manual_seed(cfg.random_seed)
    permutation = torch.randperm(n, generator=generator).tolist()
    test_indices = permutation[n_train + n_val:]
    if max_samples is not None and len(test_indices) > max_samples:
        pick = np.linspace(0, len(test_indices) - 1, max_samples, dtype=int)
        test_indices = [test_indices[i] for i in pick]
    hits = {1: 0, 3: 0, 5: 0, 10: 0}
    for i in test_indices:
        x = torch.tensor(d['prefixes'][i], dtype=torch.long, device=planners.device)[None, :]
        with torch.no_grad():
            logits = planners.slm(x)[0, -1, MATCH_BASE:MATCH_BASE+105]
        order = torch.argsort(logits, descending=True).cpu().numpy()
        y = int(d['labels'][i])
        for k in hits:
            hits[k] += int(y in order[:k])
    out = {f'top{k}': hits[k] / len(test_indices) for k in hits}
    out['test_samples'] = len(test_indices)
    return out


def _try_git_commit() -> str:
    try:
        import subprocess
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return ''


def aggregate_and_write(default_df, outdir, cfg, planners, topk, extra_meta: Optional[dict] = None):
    seed_summary = aggregate_default_dynamic(default_df)
    summary = default_df.groupby('method', as_index=False).agg(
        utility=('utility','mean'), sum_rate=('sum_rate','mean'),
        harvested_energy=('harvested_energy','mean'), outage=('outage','mean'),
        reconfiguration_rate=('reconfigured','mean'), invocation_rate=('invoked','mean'),
        repair_rate=('repaired','mean'), median_latency_ms=('latency_ms','median'),
        p95_latency_ms=('latency_ms', lambda x: np.quantile(x, 0.95)),
        mean_sca_iterations=('mean_sca_iterations','mean'),
        sca_converged_fraction=('sca_converged_fraction','mean'),
    )
    # Per-seed retention aggregated with mean/std.
    if 'utility_retention_mean' in seed_summary.columns:
        ret = seed_summary[['method', 'utility_retention_mean', 'utility_retention_std']]
        summary = summary.merge(ret, on='method', how='left')
        summary['utility_retention'] = summary['utility_retention_mean']
    else:
        oracle_u = float(summary.loc[summary.method == 'Exhaustive-SCA', 'utility'].iloc[0])
        summary['utility_retention'] = summary['utility'] / oracle_u
    for col in ('utility', 'outage', 'sum_rate', 'harvested_energy'):
        mcol, scol = f'{col}_mean', f'{col}_std'
        if mcol in seed_summary.columns:
            std_map = seed_summary.set_index('method')[scol]
            summary[f'{col}_std'] = summary['method'].map(std_map)
    summary.to_csv(outdir / 'aggregate_performance.csv', index=False)

    params = asdict(cfg)
    params.update({
        'git_commit': _try_git_commit(),
        'slm_parameters': parameter_count(planners.slm),
        'attention_parameters': parameter_count(planners.attn),
        'q_network_parameters': parameter_count(planners.qnet),
        **topk,
    })
    if extra_meta:
        params.update(extra_meta)
    (outdir / 'experiment_metadata.json').write_text(json.dumps(params, indent=2))

    # LaTeX-ready tables.
    hyper_rows = [
        ('Users / RBs', f"{cfg.users} / {cfg.resource_blocks}"),
        ('Total normalized power', f"{cfg.total_power:.2f}"),
        ('Pair power', f"{cfg.pair_power:.2f}"),
        ('Noise power', f"{cfg.noise_power:.2f}"),
        ('Residual SIC factor', f"{cfg.residual_sic:.3f}"),
        ('NOMA power fraction', f"[{cfg.alpha_min:.2f}, {cfg.alpha_max:.2f}]"),
        ('SCA maximum iterations', str(cfg.sca_max_iter)),
        ('SCA power tolerance', f"{cfg.sca_tol:.1e}"),
        ('SCA objective tolerance', f"{cfg.sca_obj_tol:.1e}"),
        ('PS ratio bounds', f"[{cfg.rho_min:.2f}, {cfg.rho_max:.2f}]"),
        ('EH saturation / half-saturation', f"{cfg.eh_max:.2f} / {cfg.eh_half_sat:.2f}"),
        ('Rate demands', '0.35, 0.50, 0.65, 0.80 bit/s/Hz'),
        ('Energy demands', '0.08, 0.12, 0.16, 0.20 normalized units'),
        ('Channel AR coefficient', f"{cfg.ar_coefficient:.2f}"),
        ('Top-M SLM candidates', str(cfg.top_m)),
        ('Reconfiguration penalty', f"{cfg.reconfiguration_penalty:.2f}"),
        ('SLM parameters', f"{parameter_count(planners.slm):,}"),
        ('Training states', '3,000'),
        ('Random seed', str(cfg.random_seed)),
        ('CSI error std (dB)', f"{cfg.csi_error_std_db:.3f}"),
        ('CSI staleness (slots)', str(cfg.csi_staleness_slots)),
    ]
    pd.DataFrame(hyper_rows, columns=['Parameter','Value']).to_csv(outdir / 'table_hyperparameters.csv', index=False)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, default=ROOT / 'models')
    ap.add_argument('--data', type=Path, default=ROOT / 'data' / 'scope_dataset_ranked_v2.npz')
    ap.add_argument('--outdir', type=Path, default=ROOT / 'results')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--csi-only', action='store_true', help='Run CSI sweeps only')
    ap.add_argument('--with-csi', action='store_true', help='Include CSI sweeps in full benchmark')
    ap.add_argument('--with-sic-eh', action='store_true', help='Run dynamic SIC/EH sweeps')
    ap.add_argument('--with-hetero', action='store_true', help='Run heterogeneous SWIPT sweep')
    ap.add_argument('--skip-retrain', action='store_true', help='Omit SCOPE-NOMA-retrain CSI curves')
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg = SimConfig()
    planners = Planners(cfg, args.model_dir)
    seeds = 3 if args.quick else 6
    slots = 80 if args.quick else 160
    planners_retrain = None
    retrain_ckpt = args.model_dir / 'scope_slm_csi.pt'
    if not args.skip_retrain and retrain_ckpt.exists():
        planners_retrain = Planners(cfg, args.model_dir, slm_filename='scope_slm_csi.pt')
    topk = compute_topk_accuracy(args.data, planners, cfg, max_samples=800 if args.quick else 1500)
    print('top-k', topk)

    if args.csi_only:
        run_csi_sweeps(cfg, planners, args.outdir, seeds, slots, planners_retrain, quick_grid=args.quick)
        return

    static_samples = 50 if args.quick else 100
    run_static_sweeps(cfg, planners, args.outdir, samples=static_samples)
    default_df = run_dynamic(
        cfg, planners, args.outdir, seeds=seeds, slots=slots,
        shock_probability=0.04, scenario='default',
    )
    if not args.quick:
        run_dynamic_sweeps(cfg, planners, args.outdir)
    if args.with_csi:
        run_csi_sweeps(cfg, planners, args.outdir, seeds, slots, planners_retrain, quick_grid=args.quick)
    if args.with_sic_eh:
        run_sic_eh_parameter_sweeps(cfg, planners, args.outdir, seeds, slots, quick_grid=args.quick)
    if args.with_hetero:
        run_hetero_swipt_sweep(cfg, planners, args.outdir, seeds, slots)
    summary = aggregate_and_write(default_df, args.outdir, cfg, planners, topk, extra_meta={
        'benchmark_seeds': seeds, 'benchmark_slots': slots,
        'slm_checkpoint': str((args.model_dir / 'scope_slm.pt').relative_to(ROOT)),
        'slm_csi_checkpoint': str((args.model_dir / 'scope_slm_csi.pt').relative_to(ROOT))
        if retrain_ckpt.exists() else None,
    })
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
