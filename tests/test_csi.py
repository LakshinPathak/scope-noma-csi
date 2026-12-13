from __future__ import annotations
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from scope_core import SimConfig, pair_tables, evaluate_matching
from csi import apply_csi_error, planner_channels
from dataclasses import replace


class CsiTests(unittest.TestCase):
    def test_zero_error_returns_copy(self):
        cfg = SimConfig(csi_error_std_db=0.0)
        rng = np.random.default_rng(1)
        ch = np.array([0.4, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.5])
        hat = apply_csi_error(ch, rng, cfg)
        np.testing.assert_allclose(hat, ch)

    def test_perfect_csi_same_utility(self):
        cfg = SimConfig(csi_error_std_db=0.0, csi_staleness_slots=0)
        ch = np.linspace(0.5, 4.0, 8)
        r = np.full(8, 0.35)
        e = np.full(8, 0.08)
        ptab, _ = pair_tables(ch, r, e, cfg)
        base = evaluate_matching(0, ch, r, e, cfg, precomputed=ptab)
        rng = np.random.default_rng(3)
        history = [ch.copy()]
        hat = planner_channels(history, rng, cfg)
        np.testing.assert_allclose(hat, ch)
        self.assertAlmostEqual(base.utility, evaluate_matching(0, ch, r, e, cfg, precomputed=ptab).utility)

    def test_hetero_eh_half_sat_users(self):
        cfg = replace(
            SimConfig(),
            eh_half_sat_users=(0.95, 1.25, 1.55, 1.25, 0.95, 1.55, 1.25, 0.95),
        )
        ch = np.linspace(0.5, 4.0, 8)
        r = np.full(8, 0.35)
        e = np.full(8, 0.08)
        ptab, _ = pair_tables(ch, r, e, cfg)
        sol = evaluate_matching(0, ch, r, e, cfg, precomputed=ptab)
        self.assertTrue(np.isfinite(sol.utility))


if __name__ == '__main__':
    unittest.main()