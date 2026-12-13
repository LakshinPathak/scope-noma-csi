from __future__ import annotations
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from scope_core import SimConfig, cached_matchings, pair_tables, evaluate_matching
from run_benchmarks import matching_lookup, rank_graph_to_actual


class ScopeCoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimConfig()

    def test_matching_count(self):
        self.assertEqual(len(cached_matchings(8)), 105)

    def test_rank_graph_direction_maps_to_stronger_decoder(self):
        channels = np.array([4.0, 0.3, 2.0, 0.8, 5.0, 1.1, 3.0, 0.5])
        order = np.argsort(channels)
        lookup = matching_lookup(self.cfg)
        mid, orientations = rank_graph_to_actual(0, (0,)*self.cfg.resource_blocks, order, self.cfg, lookup)
        matching = cached_matchings(self.cfg.users)[mid]
        for pair, orientation in zip(matching, orientations):
            first, decoder = (pair[0], pair[1]) if orientation == 0 else (pair[1], pair[0])
            self.assertGreaterEqual(channels[decoder], channels[first])

    def test_directional_tables_are_consistent(self):
        ch = np.array([0.4, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.5])
        r = np.full(8, 0.35)
        e = np.full(8, 0.08)
        optimal, directional = pair_tables(ch, r, e, self.cfg)
        self.assertEqual(len(optimal), 28)
        self.assertEqual(len(directional), 56)
        for pair, best in optimal.items():
            self.assertAlmostEqual(best.utility, max(directional[(pair, 0)].utility,
                                                     directional[(pair, 1)].utility))

    def test_matching_evaluation_returns_all_pairs(self):
        ch = np.linspace(0.5, 4.0, 8)
        r = np.full(8, 0.35)
        e = np.full(8, 0.08)
        optimal, _ = pair_tables(ch, r, e, self.cfg)
        result = evaluate_matching(0, ch, r, e, self.cfg, precomputed=optimal)
        self.assertEqual(len(result.pair_solutions), 4)
        self.assertTrue(np.isfinite(result.utility))


if __name__ == '__main__':
    unittest.main()
