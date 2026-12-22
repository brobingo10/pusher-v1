"""The release comparison counts distinct strict representatives, including zero-yield runs."""

import unittest

from experiments.release_comparison import _outcome, decisions, totals


class ReleaseComparisonTests(unittest.TestCase):
    def test_all_time_counts_toward_distinct_yield(self):
        empty = dict(seconds=10, strict=0, strict_draws=0)
        success = dict(seconds=20, strict=2, strict_draws=3)
        self.assertIsNone(totals([empty])["seconds_per_strict"])
        self.assertEqual(totals([success, empty]), dict(seconds=30, strict=2, seconds_per_strict=15))

    def test_decisions_distinguish_tolerance_only_and_incomplete_rejections(self):
        self.assertEqual(_outcome("qualified", [0.0] * 4), "strict")
        self.assertEqual(_outcome("qualified", [-1e-12, 0, 0, 0]), "tolerance_only")
        self.assertEqual(_outcome("real_space_instability", [-1.0, -1.0]), "rejected")
        self.assertEqual(_outcome("inconclusive", [0.01] * 4), "rejected")
        with self.assertRaises(ValueError):
            _outcome("qualified", [0.1, 0.1])
        group = dict(members=[0, 1], rep=0, outcome="strict")
        self.assertEqual(decisions(dict(groups=[group])), decisions(dict(groups=[dict(group, rep=1)])))
        self.assertNotEqual(
            decisions(dict(groups=[group])), decisions(dict(groups=[dict(group, outcome="tolerance_only")]))
        )
