import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anharmonic.analysis import COSTS
from anharmonic.character import translation_power
from anharmonic.cost import probe_cost
from anharmonic.data import ROOT
from anharmonic.probes import Query
from anharmonic.radial import fitted_radius, turning_point
from anharmonic.sampling import published_checkpoint, read_checkpoint
from anharmonic.scans import analytic_expansion
from anharmonic.sensitivity import points, summarize


class RadialTest(unittest.TestCase):
    def test_turns_inward(self):
        self.assertEqual(turning_point(1, 0, -4, 1), 0.5)
        self.assertEqual(turning_point(1, -5, 0, 1), 0.2)
        # Two distinct stationary points and a double root.
        self.assertAlmostEqual(turning_point(1, -6, 8, 1), 0.25)
        self.assertEqual(turning_point(1, -4, 4, 1), 1)
        self.assertEqual(turning_point(1, 0, 4, 0.25), 0.25)
        self.assertEqual(turning_point(1, 2, 0, 0.25), 0.25)
        self.assertEqual(turning_point(1, 2, -2, 0.25), 0.25)
        self.assertAlmostEqual(turning_point(1, 2, -2, 2), (1 + 3**0.5) / 2)
        self.assertAlmostEqual(turning_point(1, -1.0e8, -1, 1), 1.0e-8)
        with self.assertRaises(ValueError):
            turning_point(0, -0.05, 0.01, 1)

    def test_exact_quartic_and_nonzero_parent(self):
        a, s, r = 0.075, 0.36, 0.2
        v = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        f0 = v * 0.00035
        b, c = -1.0, -0.8 / r
        q = Query(np.ones((1, 1)), v[None], np.array([a]), v.reshape(-1, 1), v[None] * s, f0)

        def force(x):
            return f0 + (s * x + b * x**2 + c * x**3) * v

        forces = np.stack([force(a), force(-a)])
        out = fitted_radius(q, forces)
        self.assertAlmostEqual(out["radius"], r)
        self.assertAlmostEqual(out["s"], s)
        self.assertAlmostEqual(out["b"], b)
        self.assertAlmostEqual(out["c"], c)
        obs = np.array([[a, s, f0[0, 0], *forces[:, 0, 0]]])
        _, energy = analytic_expansion(obs)
        x = np.array([[2 * a, 10 * a / 3], [-2 * a, -10 * a / 3]])
        np.testing.assert_allclose(
            energy[0], -f0[0, 0] * x - s * x**2 / 2 - b * x**3 / 3 - c * x**4 / 4, atol=1.0e-12
        )

    def test_reused_selection_still_charged(self):
        draws = [
            dict(
                selection=dict(mode_ids=[12, 19]),
                parent=dict(species=["Fe"] * 4),
                network_evaluations=8,
                parent_encoder_evaluations=int(i == 0),
                force_probe_evaluations=2,
                force_probe_atoms=8,
            )
            for i in range(4)
        ]
        plan = dict(conditioning=dict(control="measured", variant="quartic"))
        work = probe_cost(plan, draws)
        self.assertEqual(work["probes"], 8)
        self.assertEqual(work["probe_atoms"], 32)

    def test_endpoint_grid(self):
        q, lengths = points([[0, 0, 0], [1 / 32.0, 0, 0]])
        self.assertEqual(lengths[:2], (512, 39))
        self.assertEqual(len(q), sum(lengths))
        self.assertFalse(((32 * q) % 1 == 0).all(1).any())
        for v in q[512:]:
            self.assertFalse(np.all((-v - q[512:]) % 1 == 0, axis=1).any())
        with self.assertRaises(ValueError):
            points([[0, 0, 0.03], [0, 0, 0]])

    def test_supplementary_cost_uses_all_evaluations(self):
        record = dict(strict=1, **{k: 100 for k in COSTS})
        row = dict(parent="p", formula="A", seed=29, v1=record, pes=record)
        proof = dict(
            negative_either=False,
            negative_both=False,
            below_floor=False,
            fc3_gamma=0.01,
            fc4_gamma=0.01,
            fc3_sobol=0.2,
            fc4_sobol=0.1,
            fc3_neighbors=None,
            fc4_neighbors=None,
            timed_seconds=0.1,
        )
        results = {
            ("p", 29, "v1", 0): proof,
            ("p", 29, "pes", 1): dict(proof, negative_either=True, fc4_gamma=-0.02),
        }
        report = summarize([row], ["v1", "pes"], results)["all_budgets"]
        self.assertEqual(report["totals"]["pes"]["near_gamma"], 1)
        self.assertEqual(report["totals"]["pes"]["covered"], 0)
        self.assertEqual(report["totals"]["v1"]["retained"], 1)
        self.assertEqual(report["per_retained"]["calls"]["baseline"], 100)
        self.assertIsNone(report["per_retained"]["calls"]["conditioned"])
        self.assertIsNone(report["per_retained"]["calls"]["ratio_ci"]["interval"])
        with self.assertRaises(ValueError):
            summarize([row], ["v1", "pes"], {})

    def test_translation_overlap_multiplet(self):
        masses = np.array([1.0, 4.0])
        normal = np.array([[1.0, -2.0], [2.0, 1.0]]) / np.sqrt(5)
        vec = np.kron(normal, np.eye(3)).astype(complex)
        frequencies = np.arange(6, dtype=float)
        weight, rank = translation_power(masses, frequencies, vec)
        self.assertAlmostEqual(weight, 1.0)
        self.assertEqual(rank, 1)
        frequencies[3] = 0.5e-6
        vec[:, [0, 3]] = vec[:, [0, 3]] @ (normal * 1j)
        weight, rank = translation_power(masses, frequencies, vec)
        self.assertAlmostEqual(weight, 0.5)
        self.assertEqual(rank, 2)


class LoaderTest(unittest.TestCase):
    def test_published_checkpoint_pins_the_selected_model(self):
        selected = published_checkpoint()
        self.assertEqual(selected, ROOT / "models/joint-pes.pt")
        with self.assertRaises(ValueError):
            published_checkpoint("other")
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            copyfile(selected.parent / "v1.1.json", directory / "v1.1.json")
            copyfile(selected.parent / "joint-pes-mixed.pt", directory / selected.name)
            with self.assertRaisesRegex(ValueError, "changed"):
                published_checkpoint(directory=directory)

    def test_compatible_models(self):
        for f in (ROOT / "models").glob("*.pt"):
            self.assertIsNone(read_checkpoint(f)["plan"]["internal_holdout"])

    def test_do_not_silently_accept_an_incompatible_model(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mistake.pt"
            for case in ("holdout", "radius", "format", "epoch", "nan"):
                data = read_checkpoint(ROOT / "models/joint-pes.pt")
                if case == "holdout":
                    data["plan"]["internal_holdout"] = 0
                if case == "radius":
                    data["probe_settings"]["radius_angstrom"] = 0.2
                if case == "format":
                    data["format"] = "pusher-joint-coefficients-v1"
                if case == "epoch":
                    data["epoch"] = 0
                if case == "nan":
                    data["modules"]["velocity"]["pes_mean"].fill_(torch.nan)
                torch.save(data, path)
                with self.assertRaises(ValueError):
                    read_checkpoint(path)
