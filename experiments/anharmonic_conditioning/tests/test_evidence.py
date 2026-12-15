import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pusher.runtime import SELECTOR_SHA
from pusher_model.joint_data import periodic_average

from anharmonic.analysis import check_study, distinct, efficiency, overlap
from anharmonic.cost import nominal_work, probe_cost
from anharmonic.portfolio import distances, transform
from anharmonic.statistics import paired_means, weights_for_clusters


class EvidenceTest(unittest.TestCase):
    def test_distinguish_single_and_four_draw_schedules(self):
        from pathlib import Path

        plan = dict(
            data={"snapshot": "example"},
            seed=29,
            cohort="labeled",
            parents=["mp-123"],
            strategy="portfolio",
            selector_sha256=SELECTOR_SHA,
            max_sites=48,
            samples=1,
            temperature=1.0,
            diversity=1.0,
        )
        args = (SimpleNamespace(identity=plan["data"]), Path("."), "labeled", 29, plan["parents"])
        with patch("anharmonic.analysis.load", return_value=plan):
            self.assertEqual(check_study(*args, samples=1), plan)
            with self.assertRaises(ValueError):
                check_study(*args)
            plan["samples"] = 4
            with self.assertRaises(ValueError):
                check_study(*args, samples=1)
            self.assertEqual(check_study(*args), plan)

    def test_probe_and_force_cell_charges(self):
        draws = [
            dict(
                selection=dict(mode_ids=[3, 5]),
                parent=dict(species=["B"] * 6),
                network_evaluations=8,
                parent_encoder_evaluations=fresh,
                force_probe_evaluations=4 * fresh,
                force_probe_atoms=24 * fresh,
            )
            for fresh in (1, 0)
        ]
        plan = dict(conditioning=dict(variant="scaled_vector", control="measured"))
        work = probe_cost(plan, draws)
        self.assertEqual(work["probes"], 4)
        self.assertEqual(work["probe_atoms"], 24)
        self.assertEqual(work["networks"], 16)
        draws[1]["force_probe_evaluations"] = 1
        with self.assertRaises(ValueError):
            probe_cost(plan, draws)
        nominal = nominal_work([dict(steps=k, sites=6) for k in (30, 50)], [dict(rep=1)])
        self.assertEqual(nominal["relax"], 86)
        self.assertEqual(nominal["relax_atoms"], 516)
        self.assertEqual(nominal["endpoint"], 74)
        self.assertEqual(nominal["endpoint_atoms"], 2 * 6 + 36 * 6 * (27 + 64))

    def test_duplicate_and_cross_arm_match(self):
        matcher = SimpleNamespace(same=lambda a, b: abs(a - b) <= 1)
        self.assertEqual(distinct([0, 1, 2, 3], matcher), [0, 2])
        # 1 can match either 0 or 2, but it cannot count twice.
        self.assertEqual(overlap([0, 2], [1], matcher), 1)
        self.assertEqual(overlap([0, 2], [1, 3], matcher), 2)

    def test_zero_yield_and_cluster_pairing(self):
        from anharmonic.analysis import COSTS

        w = weights_for_clusters(["a", "b", "b", "a"], n=1000)
        np.testing.assert_array_equal(w[:, 0], w[:, 3])
        np.testing.assert_array_equal(w[:, 1], w[:, 2])
        self.assertAlmostEqual(
            paired_means([1, 1, 2, 2], [1, 2, 3, 1], ["a", "b", "b", "a"], weights=w)["delta"], 0.25
        )
        rows = [dict(strict=int(i == 2), **{k: 2 for k in COSTS}) for i in range(4)]
        failed = [dict(row, strict=0) for row in rows]
        ratios = efficiency(rows, failed, "strict", w)["calls"]
        self.assertEqual(ratios["baseline"], 8)
        self.assertIsNone(ratios["conditioned"])
        self.assertIsNone(ratios["ratio_ci"]["interval"])

    def test_periodic_fields_and_phase(self):
        def cell(matrix, images):
            return dict(generation_matrix=matrix, source_site=[0] * len(images), source_image=images)

        a = cell([[2, 0, 0], [1, 2, 0], [0, 0, 1]], [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]])
        b = cell([[3, 0, 0], [0, 1, 0], [0, 0, 1]], [[i, 0, 0] for i in range(3)])
        rng = np.random.default_rng(93)
        x, y = rng.normal(size=(4, 3)), rng.normal(size=(3, 3))
        shifted = dict(a, source_image=(np.asarray(a["source_image"]) + [1, 0, 0]).tolist())
        matrices = distances([transform(x, a), transform(y, b), transform(x, shifted), transform(-x, a)])
        cross = (x * periodic_average(y, b, a)).sum() / 4
        expected = (x * x).sum() / 4 + (y * y).sum() / 3 - 2 * cross
        self.assertAlmostEqual(matrices["signed"][0, 1] ** 2, expected)
        for key in ("q_share", "q_amplitude", "axes"):
            self.assertLess(matrices[key][0, 2], 1.0e-7)
            self.assertLess(matrices[key][0, 3], 1.0e-7)
        self.assertAlmostEqual(matrices["direction"][0, 3], 2.0)
