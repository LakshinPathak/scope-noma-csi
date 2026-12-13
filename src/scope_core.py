"""Core simulator for SCOPE-NOMA.

The simulator uses noise-normalized effective channel gains. Each resource block
hosts one two-user power-domain NOMA group. For a fixed directed SIC graph and
fixed per-RB power, the nonlinear SWIPT harvesting requirement is inverted to
obtain the largest feasible information-decoding ratio. The remaining NOMA
power-allocation problem is a one-dimensional difference-of-concave program.
It is solved by successive convex approximation (SCA), where the concave log
interference terms are replaced by their first-order affine upper bounds. Each
SCA surrogate is a convex program and is solved to its global optimum by a
piecewise derivative search.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import numpy as np
try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*args, **kwargs):
        def wrap(fn):
            return fn
        return wrap

Pair = Tuple[int, int]
Matching = Tuple[Pair, ...]


@dataclass(frozen=True)
class SimConfig:
    users: int = 8
    resource_blocks: int = 4
    total_power: float = 12.0
    noise_power: float = 1.0
    residual_sic: float = 0.03
    rho_min: float = 0.05
    rho_max: float = 0.98
    alpha_min: float = 0.52
    alpha_max: float = 0.94
    sca_max_iter: int = 16
    sca_tol: float = 1e-5
    sca_obj_tol: float = 1e-4
    sca_bisect_iter: int = 36
    eh_max: float = 1.0
    eh_half_sat: float = 1.25
    energy_weight: float = 0.0
    fairness_weight: float = 0.30
    outage_penalty: float = 6.0
    reconfiguration_penalty: float = 0.35
    rate_trigger_margin: float = -1e-6
    energy_trigger_margin: float = -1e-6
    channel_trigger_ratio: float = 0.20
    ar_coefficient: float = 0.97
    top_m: int = 5
    random_seed: int = 20260807
    # CSI at planners only; PHY uses true channels.
    csi_error_std_db: float = 0.0
    csi_staleness_slots: int = 0
    # Per-user harvester half-saturation; empty uses scalar eh_half_sat.
    eh_half_sat_users: Tuple[float, ...] = ()

    @property
    def pair_power(self) -> float:
        return self.total_power / self.resource_blocks


@dataclass
class PairSolution:
    feasible: bool
    utility: float
    rate_sum: float
    energy_sum: float
    rates: Tuple[float, float]
    energies: Tuple[float, float]
    powers: Tuple[float, float]
    rhos: Tuple[float, float]
    orientation: int
    min_rate_margin: float
    min_energy_margin: float
    alpha: float
    sca_iterations: int = 0
    sca_converged: bool = True
    objective_trace: Tuple[float, ...] = tuple()


@dataclass
class GraphSolution:
    feasible: bool
    utility: float
    rate_sum: float
    energy_sum: float
    outage_fraction: float
    min_rate_margin: float
    min_energy_margin: float
    matching_id: int
    matching: Matching
    orientations: Tuple[int, ...]
    pair_solutions: Tuple[PairSolution, ...]


def all_perfect_matchings(n: int) -> List[Matching]:
    if n % 2:
        raise ValueError("The user count must be even.")

    def rec(items: Tuple[int, ...]) -> Iterable[Matching]:
        if not items:
            yield tuple()
            return
        first = items[0]
        for idx in range(1, len(items)):
            second = items[idx]
            rest = items[1:idx] + items[idx + 1 :]
            for tail in rec(rest):
                pair = (min(first, second), max(first, second))
                yield tuple(sorted((pair,) + tail))

    return sorted(set(rec(tuple(range(n)))))


@lru_cache(maxsize=None)
def cached_matchings(n: int) -> Tuple[Matching, ...]:
    return tuple(all_perfect_matchings(n))


def matching_edge_set(matching: Matching) -> frozenset[Pair]:
    return frozenset(tuple(sorted(p)) for p in matching)


def graph_distance(a: Matching, b: Matching) -> int:
    """Number of user-pair edges replaced between two perfect matchings."""
    if not a or not b:
        return len(a) if a else len(b)
    return len(matching_edge_set(a).symmetric_difference(matching_edge_set(b))) // 2


def eh_output(rf_input: np.ndarray | float, cfg: SimConfig) -> np.ndarray | float:
    """Saturating monotone harvester model Emax*z/(z+z50)."""
    z = np.maximum(rf_input, 0.0)
    return cfg.eh_max * z / (z + cfg.eh_half_sat + 1e-12)


def required_rf_input(e_min: float, cfg: SimConfig) -> float:
    if e_min <= 0:
        return 0.0
    if e_min >= cfg.eh_max:
        return math.inf
    return e_min * cfg.eh_half_sat / (cfg.eh_max - e_min)


def largest_feasible_rho(channel: float, pair_power: float, e_min: float, cfg: SimConfig) -> Optional[float]:
    z_req = required_rf_input(float(e_min), cfg)
    if not np.isfinite(z_req) or channel <= 0:
        return None
    rho = 1.0 - z_req / max(channel * pair_power, 1e-12)
    rho = min(cfg.rho_max, rho)
    if rho < cfg.rho_min:
        return None
    return float(rho)


def _actual_pair_rates(
    p_first: float,
    pair_power: float,
    h_first: float,
    h_decoder: float,
    rho_first: float,
    rho_decoder: float,
    cfg: SimConfig,
) -> Tuple[float, float, float, float]:
    """Return first-user rate, decoder rate, and the two first-message rates."""
    p_decoder = pair_power - p_first
    n0 = cfg.noise_power
    c_f = rho_first * h_first
    c_d = rho_decoder * h_decoder
    r_first_self = math.log2((n0 + c_f * pair_power) / (n0 + c_f * p_decoder))
    r_decoder_first = math.log2((n0 + c_d * pair_power) / (n0 + c_d * p_decoder))
    r_first = min(r_first_self, r_decoder_first)
    r_decoder = math.log2(
        (n0 + c_d * (p_decoder + cfg.residual_sic * p_first))
        / (n0 + c_d * cfg.residual_sic * p_first)
    )
    return float(r_first), float(r_decoder), float(r_first_self), float(r_decoder_first)


def _actual_feasible_power_interval(
    pair_power: float,
    h_first: float,
    h_decoder: float,
    rho_first: float,
    rho_decoder: float,
    r_first_min: float,
    r_decoder_min: float,
    cfg: SimConfig,
) -> Tuple[float, float]:
    """Closed-form feasible interval for the first-decoded user's power."""
    n0 = cfg.noise_power
    lower = cfg.alpha_min * pair_power
    upper = cfg.alpha_max * pair_power

    gamma_f = 2.0 ** r_first_min
    for c in (rho_first * h_first, rho_decoder * h_decoder):
        root = pair_power - (((n0 + c * pair_power) / gamma_f) - n0) / max(c, 1e-15)
        lower = max(lower, root)

    gamma_d = 2.0 ** r_decoder_min
    c_d = rho_decoder * h_decoder
    denom = c_d * ((1.0 - cfg.residual_sic) + gamma_d * cfg.residual_sic)
    upper_rate = (c_d * pair_power - (gamma_d - 1.0) * n0) / max(denom, 1e-15)
    upper = min(upper, upper_rate)
    return float(lower), float(upper)


def _pair_information_utility(r_first: float, r_decoder: float, cfg: SimConfig) -> float:
    eps = 1e-6
    return float(
        r_first + r_decoder
        + cfg.fairness_weight * (math.log(r_first + eps) + math.log(r_decoder + eps))
    )


def _solve_orientation_sca(
    first: int,
    decoder: int,
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
) -> Optional[Tuple[float, float, float, float, float, float, Tuple[float, ...], bool]]:
    """SCA solver for one fixed SIC direction.

    The nonlinear EH constraints are first inverted. Because the objective is
    monotonically increasing in the information-decoding ratio and contains no
    reward for excess harvested energy, the optimal rho is the largest value
    satisfying the EH floor. With rho fixed at that boundary, the two rate
    expressions become differences of concave logarithms in the power split.
    At each SCA iteration, the second logarithm is replaced by its tangent upper
    bound, yielding a globally solvable concave surrogate.
    """
    P = cfg.pair_power
    h_f = float(channels[first])
    h_d = float(channels[decoder])
    rho_f = largest_feasible_rho(h_f, P, float(e_min[first]), cfg)
    rho_d = largest_feasible_rho(h_d, P, float(e_min[decoder]), cfg)
    if rho_f is None or rho_d is None:
        return None

    lower, upper = _actual_feasible_power_interval(
        P, h_f, h_d, rho_f, rho_d,
        float(r_min[first]), float(r_min[decoder]), cfg,
    )
    if lower > upper + 1e-10:
        return None
    lower = max(lower, cfg.alpha_min * P)
    upper = min(upper, cfg.alpha_max * P)
    if lower > upper + 1e-10:
        return None

    p = 0.5 * (lower + upper)
    trace: List[float] = []
    converged = False
    log2e = 1.0 / math.log(2.0)
    eps_log = 1e-6

    for _ in range(cfg.sca_max_iter):
        p0 = float(p)
        p_dec0 = P - p0

        # Lower bounds for the first-decoded message at its own receiver and
        # at the SIC receiver. With fixed total power these are affine in p.
        affine = []
        for c in (rho_f * h_f, rho_d * h_d):
            denom0 = cfg.noise_power + c * p_dec0
            slope = c * log2e / denom0
            intercept = math.log2(cfg.noise_power + c * P) - math.log2(denom0) - slope * p0
            affine.append((intercept, slope))

        # Decoder's own-rate lower bound: concave first log minus the tangent
        # upper bound of the residual-interference log.
        c_d = rho_d * h_d
        b0 = cfg.noise_power + c_d * cfg.residual_sic * p0
        log_b0 = math.log2(b0)
        slope_b = c_d * cfg.residual_sic * log2e / b0

        def first_lb(x: float) -> Tuple[float, float]:
            vals = [b + m * x for b, m in affine]
            j = 0 if vals[0] <= vals[1] else 1
            return float(vals[j]), float(affine[j][1])

        def decoder_lb_and_derivative(x: float) -> Tuple[float, float]:
            a = cfg.noise_power + c_d * (P - (1.0 - cfg.residual_sic) * x)
            val = math.log2(a) - log_b0 - slope_b * (x - p0)
            der = -c_d * (1.0 - cfg.residual_sic) * log2e / a - slope_b
            return float(val), float(der)

        # The surrogate rate constraints define a convex interval.
        lq = lower
        for b, m in affine:
            lq = max(lq, (float(r_min[first]) - b) / max(m, 1e-15))
        uq = upper
        td_u, _ = decoder_lb_and_derivative(uq)
        if td_u < float(r_min[decoder]):
            lo, hi = lq, uq
            td_l, _ = decoder_lb_and_derivative(lo)
            if td_l < float(r_min[decoder]) - 1e-10:
                return None
            for _ in range(cfg.sca_bisect_iter):
                mid = 0.5 * (lo + hi)
                if decoder_lb_and_derivative(mid)[0] >= float(r_min[decoder]):
                    lo = mid
                else:
                    hi = mid
            uq = lo
        if lq > uq + 1e-10:
            return None

        def surrogate_value(x: float) -> float:
            tf, _ = first_lb(x)
            td, _ = decoder_lb_and_derivative(x)
            if tf <= 0.0 or td <= 0.0:
                return -1e100
            return float(tf + td + cfg.fairness_weight * (
                math.log(tf + eps_log) + math.log(td + eps_log)
            ))

        def surrogate_derivative(x: float) -> float:
            tf, dtf = first_lb(x)
            td, dtd = decoder_lb_and_derivative(x)
            return float(
                dtf + dtd
                + cfg.fairness_weight * (
                    dtf / (tf + eps_log) + dtd / (td + eps_log)
                )
            )

        # The minimum of the two affine first-message bounds creates at most
        # one kink. On each side the surrogate is differentiable and concave.
        candidates = [lq, uq]
        b0a, m0 = affine[0]
        b1a, m1 = affine[1]
        kink = None
        if abs(m0 - m1) > 1e-14:
            k = (b1a - b0a) / (m0 - m1)
            if lq < k < uq:
                kink = float(k)
                candidates.append(kink)

        cuts = [lq, uq] if kink is None else [lq, kink, uq]
        cuts = sorted(cuts)
        for a, b in zip(cuts[:-1], cuts[1:]):
            aa = a + 1e-11 * (1.0 + abs(a))
            bb = b - 1e-11 * (1.0 + abs(b))
            if aa >= bb:
                continue
            da = surrogate_derivative(aa)
            db = surrogate_derivative(bb)
            if da == 0.0:
                candidates.append(aa)
            elif db == 0.0:
                candidates.append(bb)
            elif da * db < 0.0:
                lo, hi = aa, bb
                for _ in range(cfg.sca_bisect_iter):
                    mid = 0.5 * (lo + hi)
                    if surrogate_derivative(mid) > 0.0:
                        lo = mid
                    else:
                        hi = mid
                candidates.append(0.5 * (lo + hi))

        p = float(max(candidates, key=surrogate_value))
        r_f, r_d, _, _ = _actual_pair_rates(p, P, h_f, h_d, rho_f, rho_d, cfg)
        trace.append(_pair_information_utility(r_f, r_d, cfg))
        power_stop = abs(p - p0) <= cfg.sca_tol * max(1.0, P)
        objective_stop = len(trace) >= 2 and abs(trace[-1] - trace[-2]) <= cfg.sca_obj_tol
        if power_stop or objective_stop:
            converged = True
            break

    r_f, r_d, _, _ = _actual_pair_rates(p, P, h_f, h_d, rho_f, rho_d, cfg)
    return p, rho_f, rho_d, r_f, r_d, P - p, tuple(trace), converged


def solve_pair(
    u: int,
    v: int,
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
    forced_orientation: Optional[int] = None,
) -> PairSolution:
    """Solve one two-user NOMA-SWIPT group with fixed-direction SCA."""
    orientations = [forced_orientation] if forced_orientation in (0, 1) else [0, 1]
    best: Optional[PairSolution] = None
    P = cfg.pair_power

    for orientation in orientations:
        first, decoder = (u, v) if orientation == 0 else (v, u)
        solved = _solve_orientation_sca(first, decoder, channels, r_min, e_min, cfg)
        if solved is None:
            continue
        p_first, rho_first, rho_decoder, r_first, r_decoder, p_decoder, trace, converged = solved
        e_first = float(eh_output((1.0 - rho_first) * float(channels[first]) * P, cfg))
        e_decoder = float(eh_output((1.0 - rho_decoder) * float(channels[decoder]) * P, cfg))
        rates_by_user = {first: r_first, decoder: r_decoder}
        energies_by_user = {first: e_first, decoder: e_decoder}
        powers_by_user = {first: p_first, decoder: p_decoder}
        rhos_by_user = {first: rho_first, decoder: rho_decoder}
        feasible = (
            r_first + 1e-8 >= float(r_min[first])
            and r_decoder + 1e-8 >= float(r_min[decoder])
            and e_first + 1e-8 >= float(e_min[first])
            and e_decoder + 1e-8 >= float(e_min[decoder])
        )
        utility = _pair_information_utility(r_first, r_decoder, cfg)
        if not feasible:
            utility -= cfg.outage_penalty
        candidate = PairSolution(
            feasible=bool(feasible), utility=float(utility),
            rate_sum=float(r_first + r_decoder), energy_sum=float(e_first + e_decoder),
            rates=(rates_by_user[u], rates_by_user[v]),
            energies=(energies_by_user[u], energies_by_user[v]),
            powers=(powers_by_user[u], powers_by_user[v]),
            rhos=(rhos_by_user[u], rhos_by_user[v]), orientation=int(orientation),
            min_rate_margin=float(min(rates_by_user[u] - r_min[u], rates_by_user[v] - r_min[v])),
            min_energy_margin=float(min(energies_by_user[u] - e_min[u], energies_by_user[v] - e_min[v])),
            alpha=float(p_first / P), sca_iterations=len(trace),
            sca_converged=bool(converged), objective_trace=trace,
        )
        if best is None or candidate.utility > best.utility:
            best = candidate

    if best is not None:
        return best
    return PairSolution(
        feasible=False, utility=-cfg.outage_penalty * 2.0, rate_sum=0.0, energy_sum=0.0,
        rates=(0.0, 0.0), energies=(0.0, 0.0), powers=(0.0, 0.0),
        rhos=(cfg.rho_min, cfg.rho_min), orientation=0,
        min_rate_margin=float(-max(r_min[u], r_min[v])),
        min_energy_margin=float(-max(e_min[u], e_min[v])), alpha=cfg.alpha_min,
        sca_iterations=0, sca_converged=False, objective_trace=tuple(),
    )



@njit(cache=True)
def _eh_output_nb(z: float, eh_max: float, half_sat: float) -> float:
    if z < 0.0:
        z = 0.0
    return eh_max * z / (z + half_sat + 1e-12)


@njit(cache=True)
def _required_rf_nb(e_min: float, eh_max: float, half_sat: float) -> float:
    if e_min <= 0.0:
        return 0.0
    if e_min >= eh_max:
        return 1e300
    return e_min * half_sat / (eh_max - e_min)


@njit(cache=True)
def _rho_star_nb(h: float, P: float, e_min: float, rho_min: float, rho_max: float,
                 eh_max: float, half_sat: float) -> float:
    z = _required_rf_nb(e_min, eh_max, half_sat)
    if z > 1e200 or h <= 0.0:
        return -1.0
    rho = 1.0 - z / max(h * P, 1e-15)
    if rho > rho_max:
        rho = rho_max
    if rho < rho_min:
        return -1.0
    return rho


@njit(cache=True)
def _actual_rates_nb(p: float, P: float, hf: float, hd: float, rf: float, rd: float,
                     noise: float, residual: float):
    pd = P - p
    cf = rf * hf
    cd = rd * hd
    rff = math.log2((noise + cf * P) / (noise + cf * pd))
    rdf = math.log2((noise + cd * P) / (noise + cd * pd))
    rfirst = rff if rff < rdf else rdf
    rdec = math.log2((noise + cd * (pd + residual * p)) /
                    (noise + cd * residual * p))
    return rfirst, rdec


@njit(cache=True)
def _utility_nb(rf: float, rd: float, fairness: float) -> float:
    return rf + rd + fairness * (math.log(rf + 1e-6) + math.log(rd + 1e-6))


@njit(cache=True)
def _solve_orientation_nb(
    hf: float, hd: float, rfmin: float, rdmin: float, efmin: float, edmin: float,
    P: float, noise: float, residual: float, rho_min: float, rho_max: float,
    alpha_min: float, alpha_max: float, eh_max: float, half_sat_f: float, half_sat_d: float,
    fairness: float, max_iter: int, power_tol: float, obj_tol: float, bisect_iter: int,
):
    rho_f = _rho_star_nb(hf, P, efmin, rho_min, rho_max, eh_max, half_sat_f)
    rho_d = _rho_star_nb(hd, P, edmin, rho_min, rho_max, eh_max, half_sat_d)
    if rho_f < 0.0 or rho_d < 0.0:
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rho_min, rho_min, 0, 0)

    lower = alpha_min * P
    upper = alpha_max * P
    gamma_f = 2.0 ** rfmin
    cf = rho_f * hf
    cd = rho_d * hd
    root = P - (((noise + cf * P) / gamma_f) - noise) / max(cf, 1e-15)
    if root > lower:
        lower = root
    root = P - (((noise + cd * P) / gamma_f) - noise) / max(cd, 1e-15)
    if root > lower:
        lower = root
    gamma_d = 2.0 ** rdmin
    denom = cd * ((1.0 - residual) + gamma_d * residual)
    upper_rate = (cd * P - (gamma_d - 1.0) * noise) / max(denom, 1e-15)
    if upper_rate < upper:
        upper = upper_rate
    if lower > upper + 1e-10:
        return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rho_f, rho_d, 0, 0)

    p = 0.5 * (lower + upper)
    prev_obj = -1e300
    converged = 0
    log2e = 1.0 / math.log(2.0)
    final_it = 0

    for it in range(max_iter):
        final_it = it + 1
        p0 = p
        pdec0 = P - p0
        d0 = noise + cf * pdec0
        m0 = cf * log2e / d0
        b0 = math.log2(noise + cf * P) - math.log2(d0) - m0 * p0
        d1 = noise + cd * pdec0
        m1 = cd * log2e / d1
        b1 = math.log2(noise + cd * P) - math.log2(d1) - m1 * p0
        B0 = noise + cd * residual * p0
        logB0 = math.log2(B0)
        slopeB = cd * residual * log2e / B0

        lq = lower
        r0 = (rfmin - b0) / max(m0, 1e-15)
        r1 = (rfmin - b1) / max(m1, 1e-15)
        if r0 > lq:
            lq = r0
        if r1 > lq:
            lq = r1
        uq = upper

        def dec_lb(x):
            A = noise + cd * (P - (1.0 - residual) * x)
            return math.log2(A) - logB0 - slopeB * (x - p0)

        if dec_lb(uq) < rdmin:
            lo = lq
            hi = uq
            if dec_lb(lo) < rdmin - 1e-10:
                return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rho_f, rho_d, final_it, 0)
            for _ in range(bisect_iter):
                mid = 0.5 * (lo + hi)
                if dec_lb(mid) >= rdmin:
                    lo = mid
                else:
                    hi = mid
            uq = lo
        if lq > uq + 1e-10:
            return (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rho_f, rho_d, final_it, 0)

        def surrogate(x):
            t0 = b0 + m0 * x
            t1 = b1 + m1 * x
            tf = t0 if t0 < t1 else t1
            td = dec_lb(x)
            if tf <= 0.0 or td <= 0.0:
                return -1e300
            return tf + td + fairness * (math.log(tf + 1e-6) + math.log(td + 1e-6))

        # Global solution of the one-dimensional concave surrogate by ternary search.
        lo = lq
        hi = uq
        for _ in range(34):
            mleft = lo + (hi - lo) / 3.0
            mright = hi - (hi - lo) / 3.0
            if surrogate(mleft) < surrogate(mright):
                lo = mleft
            else:
                hi = mright
        p = 0.5 * (lo + hi)
        rf_rate, rd_rate = _actual_rates_nb(p, P, hf, hd, rho_f, rho_d, noise, residual)
        obj = _utility_nb(rf_rate, rd_rate, fairness)
        if abs(p - p0) <= power_tol * max(1.0, P) or (it > 0 and abs(obj - prev_obj) <= obj_tol):
            converged = 1
            prev_obj = obj
            break
        prev_obj = obj

    rf_rate, rd_rate = _actual_rates_nb(p, P, hf, hd, rho_f, rho_d, noise, residual)
    ef = _eh_output_nb((1.0 - rho_f) * hf * P, eh_max, half_sat_f)
    ed = _eh_output_nb((1.0 - rho_d) * hd * P, eh_max, half_sat_d)
    return (1, _utility_nb(rf_rate, rd_rate, fairness), rf_rate, rd_rate,
            ef, ed, p, rho_f, rho_d, final_it, converged)


def _pair_solution_from_nb(
    u: int, v: int, orientation: int, result, channels: np.ndarray,
    r_min: np.ndarray, e_min: np.ndarray, cfg: SimConfig,
) -> PairSolution:
    ok, utility, r_first, r_decoder, e_first, e_decoder, p_first, rho_first, rho_decoder, iters, conv = result
    if not ok:
        return PairSolution(
            feasible=False, utility=-cfg.outage_penalty * 2.0, rate_sum=0.0, energy_sum=0.0,
            rates=(0.0, 0.0), energies=(0.0, 0.0), powers=(0.0, 0.0),
            rhos=(cfg.rho_min, cfg.rho_min), orientation=int(orientation),
            min_rate_margin=float(-max(r_min[u], r_min[v])),
            min_energy_margin=float(-max(e_min[u], e_min[v])), alpha=cfg.alpha_min,
            sca_iterations=int(iters), sca_converged=False, objective_trace=tuple(),
        )
    first, decoder = (u, v) if orientation == 0 else (v, u)
    p_decoder = cfg.pair_power - float(p_first)
    rates_by_user = {first: float(r_first), decoder: float(r_decoder)}
    energies_by_user = {first: float(e_first), decoder: float(e_decoder)}
    powers_by_user = {first: float(p_first), decoder: float(p_decoder)}
    rhos_by_user = {first: float(rho_first), decoder: float(rho_decoder)}
    feasible = (
        rates_by_user[first] + 1e-8 >= float(r_min[first])
        and rates_by_user[decoder] + 1e-8 >= float(r_min[decoder])
        and energies_by_user[first] + 1e-8 >= float(e_min[first])
        and energies_by_user[decoder] + 1e-8 >= float(e_min[decoder])
    )
    if not feasible:
        utility -= cfg.outage_penalty
    return PairSolution(
        feasible=bool(feasible), utility=float(utility),
        rate_sum=float(r_first + r_decoder), energy_sum=float(e_first + e_decoder),
        rates=(rates_by_user[u], rates_by_user[v]), energies=(energies_by_user[u], energies_by_user[v]),
        powers=(powers_by_user[u], powers_by_user[v]), rhos=(rhos_by_user[u], rhos_by_user[v]),
        orientation=int(orientation),
        min_rate_margin=float(min(rates_by_user[u] - r_min[u], rates_by_user[v] - r_min[v])),
        min_energy_margin=float(min(energies_by_user[u] - e_min[u], energies_by_user[v] - e_min[v])),
        alpha=float(p_first / cfg.pair_power), sca_iterations=int(iters),
        sca_converged=bool(conv), objective_trace=tuple(),
    )

def _eh_half_sat_for_user(cfg: SimConfig, user: int) -> float:
    if cfg.eh_half_sat_users:
        return float(cfg.eh_half_sat_users[user])
    return float(cfg.eh_half_sat)


def pair_tables(
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
) -> Tuple[Dict[Pair, PairSolution], Dict[Tuple[Pair, int], PairSolution]]:
    """Build optimal and direction-specific pair tables with the JIT SCA kernel."""
    optimal: Dict[Pair, PairSolution] = {}
    directional: Dict[Tuple[Pair, int], PairSolution] = {}
    for u, v in combinations(range(cfg.users), 2):
        pair = (u, v)
        half_u = _eh_half_sat_for_user(cfg, u)
        half_v = _eh_half_sat_for_user(cfg, v)
        raw0 = _solve_orientation_nb(
            float(channels[u]), float(channels[v]), float(r_min[u]), float(r_min[v]),
            float(e_min[u]), float(e_min[v]), cfg.pair_power, cfg.noise_power,
            cfg.residual_sic, cfg.rho_min, cfg.rho_max, cfg.alpha_min, cfg.alpha_max,
            cfg.eh_max, half_u, half_v, cfg.fairness_weight, cfg.sca_max_iter,
            cfg.sca_tol, cfg.sca_obj_tol, cfg.sca_bisect_iter,
        )
        raw1 = _solve_orientation_nb(
            float(channels[v]), float(channels[u]), float(r_min[v]), float(r_min[u]),
            float(e_min[v]), float(e_min[u]), cfg.pair_power, cfg.noise_power,
            cfg.residual_sic, cfg.rho_min, cfg.rho_max, cfg.alpha_min, cfg.alpha_max,
            cfg.eh_max, half_v, half_u, cfg.fairness_weight, cfg.sca_max_iter,
            cfg.sca_tol, cfg.sca_obj_tol, cfg.sca_bisect_iter,
        )
        s0 = _pair_solution_from_nb(u, v, 0, raw0, channels, r_min, e_min, cfg)
        s1 = _pair_solution_from_nb(u, v, 1, raw1, channels, r_min, e_min, cfg)
        directional[(pair, 0)] = s0
        directional[(pair, 1)] = s1
        optimal[pair] = s0 if s0.utility >= s1.utility else s1
    return optimal, directional


def pair_table(
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
) -> Dict[Pair, PairSolution]:
    return pair_tables(channels, r_min, e_min, cfg)[0]


def evaluate_matching(
    matching_id: int,
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
    previous_matching: Optional[Matching] = None,
    forced_orientations: Optional[Sequence[int]] = None,
    precomputed: Optional[Dict[Pair, PairSolution]] = None,
    precomputed_directional: Optional[Dict[Tuple[Pair, int], PairSolution]] = None,
) -> GraphSolution:
    matching = cached_matchings(cfg.users)[matching_id]
    pairs: List[PairSolution] = []
    for idx, pair in enumerate(matching):
        orientation = None if forced_orientations is None else int(forced_orientations[idx])
        if orientation is None and precomputed is not None:
            sol = precomputed[pair]
        elif orientation is not None and precomputed_directional is not None:
            sol = precomputed_directional[(pair, orientation)]
        else:
            sol = solve_pair(pair[0], pair[1], channels, r_min, e_min, cfg, orientation)
        pairs.append(sol)

    utility = sum(p.utility for p in pairs)
    if previous_matching is not None:
        utility -= cfg.reconfiguration_penalty * graph_distance(matching, previous_matching)
    rate_sum = sum(p.rate_sum for p in pairs)
    energy_sum = sum(p.energy_sum for p in pairs)
    violated_users = sum(0 if p.feasible else 2 for p in pairs)
    feasible = all(p.feasible for p in pairs)
    return GraphSolution(
        feasible=feasible,
        utility=float(utility),
        rate_sum=float(rate_sum),
        energy_sum=float(energy_sum),
        outage_fraction=float(violated_users / cfg.users),
        min_rate_margin=float(min(p.min_rate_margin for p in pairs)),
        min_energy_margin=float(min(p.min_energy_margin for p in pairs)),
        matching_id=int(matching_id),
        matching=matching,
        orientations=tuple(p.orientation for p in pairs),
        pair_solutions=tuple(pairs),
    )


def exhaustive_graph(
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
    previous_matching: Optional[Matching] = None,
) -> GraphSolution:
    ptab = pair_table(channels, r_min, e_min, cfg)
    best: Optional[GraphSolution] = None
    for mid in range(len(cached_matchings(cfg.users))):
        sol = evaluate_matching(mid, channels, r_min, e_min, cfg, previous_matching, precomputed=ptab)
        if best is None or sol.utility > best.utility:
            best = sol
    assert best is not None
    return best


def candidate_graphs(
    candidate_ids: Sequence[int],
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
    previous_matching: Optional[Matching],
    candidate_orientations: Optional[Dict[int, Sequence[int]]] = None,
) -> List[GraphSolution]:
    ptab = pair_table(channels, r_min, e_min, cfg)
    out: List[GraphSolution] = []
    for mid in candidate_ids:
        ori = None if candidate_orientations is None else candidate_orientations.get(int(mid))
        out.append(
            evaluate_matching(
                int(mid), channels, r_min, e_min, cfg, previous_matching,
                forced_orientations=ori, precomputed=None if ori is not None else ptab,
            )
        )
    return out


def local_repair(
    seed_id: int,
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
    previous_matching: Optional[Matching],
) -> GraphSolution:
    """Minimum-change repair by testing all one-pair-exchange neighbors."""
    matchings = cached_matchings(cfg.users)
    seed = matchings[seed_id]
    seed_edges = matching_edge_set(seed)
    neighbor_ids = [
        idx for idx, m in enumerate(matchings)
        if graph_distance(seed, m) <= 2
    ]
    ptab = pair_table(channels, r_min, e_min, cfg)
    best: Optional[GraphSolution] = None
    for mid in neighbor_ids:
        sol = evaluate_matching(mid, channels, r_min, e_min, cfg, previous_matching, precomputed=ptab)
        repair_cost = graph_distance(matchings[mid], seed)
        sol.utility -= 0.25 * repair_cost
        if best is None or (sol.feasible and not best.feasible) or sol.utility > best.utility:
            best = sol
    assert best is not None
    return best


def channel_disparity_matching(channels: np.ndarray, cfg: SimConfig) -> int:
    order = list(np.argsort(channels))
    pairs = []
    while order:
        weak = int(order.pop(0))
        strong = int(order.pop(-1))
        pairs.append((min(weak, strong), max(weak, strong)))
    m = tuple(sorted(pairs))
    return cached_matchings(cfg.users).index(m)


def random_matching_id(rng: np.random.Generator, cfg: SimConfig) -> int:
    return int(rng.integers(0, len(cached_matchings(cfg.users))))


def oma_solution(
    channels: np.ndarray,
    r_min: np.ndarray,
    e_min: np.ndarray,
    cfg: SimConfig,
) -> GraphSolution:
    """OMA lower bound with half-slot service per user and equal RB power."""
    rates = []
    energies = []
    margins_r = []
    margins_e = []
    feasible_flags = []
    for k in range(cfg.users):
        rho = largest_feasible_rho(float(channels[k]), cfg.pair_power, float(e_min[k]), cfg)
        if rho is None:
            rate, energy, feasible = 0.0, 0.0, False
        else:
            rate = 0.5 * math.log2(1.0 + rho * channels[k] * cfg.pair_power / cfg.noise_power)
            energy = float(eh_output((1.0 - rho) * channels[k] * cfg.pair_power, cfg))
            feasible = rate + 1e-9 >= r_min[k] and energy + 1e-9 >= e_min[k]
        rates.append(rate)
        energies.append(energy)
        margins_r.append(rate - r_min[k])
        margins_e.append(energy - e_min[k])
        feasible_flags.append(feasible)

    utility = sum(rates)
    utility += cfg.fairness_weight * sum(math.log(r + 1e-6) for r in rates)
    utility -= cfg.outage_penalty * sum(not x for x in feasible_flags)
    matching = cached_matchings(cfg.users)[0]
    return GraphSolution(
        feasible=all(feasible_flags),
        utility=float(utility),
        rate_sum=float(sum(rates)),
        energy_sum=float(sum(energies)),
        outage_fraction=float(sum(not x for x in feasible_flags) / cfg.users),
        min_rate_margin=float(min(margins_r)),
        min_energy_margin=float(min(margins_e)),
        matching_id=-1,
        matching=matching,
        orientations=(0,) * cfg.resource_blocks,
        pair_solutions=tuple(),
    )


def sample_static_state(rng: np.random.Generator, cfg: SimConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Effective gains combine large-scale disparity and Rayleigh fading, normalized by receiver noise.
    large_scale_db = rng.uniform(-2.0, 11.0, size=cfg.users)
    small_scale = rng.exponential(scale=1.0, size=cfg.users)
    channels = np.maximum(10.0 ** (large_scale_db / 10.0) * small_scale, 0.03)
    r_min = rng.choice(np.array([0.35, 0.50, 0.65, 0.80]), size=cfg.users, replace=True)
    e_min = rng.choice(np.array([0.08, 0.12, 0.16, 0.20]), size=cfg.users, replace=True)
    return channels.astype(np.float64), r_min.astype(np.float64), e_min.astype(np.float64)


def evolve_channels(
    previous: np.ndarray,
    rng: np.random.Generator,
    cfg: SimConfig,
    shock_probability: float = 0.04,
) -> np.ndarray:
    log_prev = np.log(np.maximum(previous, 1e-4))
    innovation = rng.normal(0.0, 0.30, size=cfg.users)
    log_new = cfg.ar_coefficient * log_prev + math.sqrt(1.0 - cfg.ar_coefficient**2) * innovation
    new = np.exp(log_new)
    if rng.random() < shock_probability:
        affected = rng.choice(cfg.users, size=max(1, cfg.users // 4), replace=False)
        new[affected] *= rng.uniform(0.25, 0.55, size=len(affected))
    return np.clip(new, 0.03, 30.0)


def trigger_required(
    previous_channels: np.ndarray,
    channels: np.ndarray,
    current_solution: GraphSolution,
    cfg: SimConfig,
) -> bool:
    relative_change = float(np.max(np.abs(channels - previous_channels) / np.maximum(previous_channels, 1e-6)))
    return bool(
        (not current_solution.feasible)
        or current_solution.min_rate_margin < cfg.rate_trigger_margin
        or current_solution.min_energy_margin < cfg.energy_trigger_margin
        or relative_change > cfg.channel_trigger_ratio
    )
