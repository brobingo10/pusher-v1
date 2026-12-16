"""Regression checks for the v1.1 models, zero-pressure stage and evidence binding."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.units import GPa

from pusher import Config, evaluate, generate, variable, verify
from pusher.artifacts import load, save, sha
from pusher.physics import fd, geometry
from pusher.pipeline import _receipt
from pusher.runtime import (
    JOINT_SHA,
    SELECTOR_SHA,
    VARIABLE_JOINT_SHA,
    VARIABLE_SELECTOR_SHA,
    Session,
)
from pusher_selector.vc_labels import jobs
from pusher_selector.vc_train import fold, train

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "examples/mp-1256"
TACE = Path(os.environ.get("TACE_CHECKPOINT", ROOT / "models/TACE-OAM-L.pt"))


class Elastic(Calculator):
    """A cell with a known equilibrium volume, zero site forces at every step."""

    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        volume = atoms.get_volume()
        strain = np.log(volume / 27.0)
        self.results = dict(
            energy=13.5 * strain**2,
            forces=np.zeros((len(atoms), 3)),
            stress=27.0 * strain / volume * np.eye(3),
        )


class VariableTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "output"
        self.initial = geometry(Atoms("Al", cell=np.eye(3) * 3.12, pbc=True))
        self.cfg = Config(generator="flow", cell="variable", device="cpu", samples=2)

    def test_matching_weights_and_policy(self):
        fixed = Session(Config(generator="flow", cell="fixed", device="cpu")).identity
        self.assertEqual(fixed["selector_sha256"], SELECTOR_SHA)
        self.assertEqual(fixed["checkpoint_sha256"], JOINT_SHA)
        vc = Session(self.cfg).identity
        self.assertEqual(vc["selector_sha256"], VARIABLE_SELECTOR_SHA)
        self.assertEqual(vc["checkpoint_sha256"], VARIABLE_JOINT_SHA)
        self.assertEqual(vc["strategy"], "portfolio")
        self.assertEqual(
            vc["cell_protocol"], "d2001970f1822ddad36b136ebd2bc0321895b41e70975e1479b8deca1ccf9143"
        )
        self.assertEqual(vc["protocol"], fixed["protocol"])
        with self.assertRaises(ValueError):
            Config(cell="isotropic")
        with patch("pusher.runtime.sha", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "digest"):
                _ = Session(self.cfg).checkpoint_digest

    def test_stress_uses_principal_values(self):
        self.assertAlmostEqual(variable.stress_norm(np.full((3, 3), -0.005 * GPa)), 0.015)
        for val, allowed in [(0.009, True), (0.011, False)]:
            obs = dict(fmax_ev_a=0.0005, stress_tensile_ev_a3=np.eye(3) * val * GPa)
            self.assertEqual(variable.passed(obs), allowed)
            self.assertFalse(variable.passed(dict(obs, fmax_ev_a=0.000501)))

    def test_stress_drives_cell_and_replay(self):
        saved = np.random.get_state()
        record = variable.relax(self.initial, Elastic(), self.out)
        path = self.out / "trajectory.npz"
        self.assertTrue(record["converged"])
        self.assertLessEqual(record["stress_gpa"], 0.01)
        self.assertGreater(record["steps"], 0)
        self.assertAlmostEqual(
            np.linalg.det(record["geometry"]["lattice_columns_angstrom"]), 27.0, delta=0.002
        )
        raw = variable.check_trajectory(self.initial, record, path)
        self.assertGreater(raw, record["energy_ev"])
        self.assertEqual(record, variable.relax(self.initial, None, self.out))
        for expected, actual in zip(saved, np.random.get_state(), strict=True):
            np.testing.assert_array_equal(expected, actual)
        with self.assertRaisesRegex(ValueError, "endpoint"):
            variable.check_trajectory(self.initial, dict(record, stress_gpa=1.0), path)
        arrays = fd._load_npz(path)
        arrays["lattice_rows"][1, 0, 0] += 0.01
        fd._save_npz(path, arrays)
        with self.assertRaisesRegex(ValueError, "record"):
            variable.check_trajectory(self.initial, record, path)
        with self.assertRaisesRegex(ValueError, "update disagreement"):
            variable.check_trajectory(self.initial, dict(record, trajectory_sha256=sha(path)), path)

    def test_split_sample_dispatch_and_cost(self):
        # Keep the expensive phonon stage synthetic. Two equal relaxations cost one verification.
        draw = dict(geometry=self.initial, parent=self.initial)
        with patch("pusher.pipeline.sample", return_value=([draw.copy(), draw.copy()], None)):
            generate(PARENT, self.out, config=self.cfg, proposals_only=True)
        cell = dict(half_mesh=dict(minimum_frequency_thz=0.1), minimum_frequency_thz=0.1)
        measurement = dict(
            decision="qualified",
            reason="harmonically_stable_target",
            cells=[dict(cell, force_cell=k) for k in (3, 4)],
        )
        with (
            patch.object(Session, "calc", new=Elastic()),
            patch("pusher.evaluation.qualify", return_value=measurement) as qualify,
            patch("pusher.evaluation.replay", return_value=dict(max_delta_thz=0.0)),
        ):
            first = evaluate(self.out, device="cpu")
            self.assertEqual(qualify.call_count, 1)
            self.assertEqual(first["cell"], "variable")
            self.assertEqual(first["counts"]["strict"], 1)
            self.assertEqual(first["counts"]["strict_draws"], 2)
            self.assertLessEqual(first["daughters"][0]["stress_gpa"], 0.01)
            self.assertEqual(first["counts"]["nominal_atom_evaluations"], first["counts"]["steps"] + 6 + 548)
            self.assertEqual(verify(self.out), first)
        plan = self.out / "plan.json"
        save(plan, dict(load(plan), cell_protocol="swapped"))
        save(self.out / "receipt.json", _receipt(self.out))
        with self.assertRaisesRegex(ValueError, "cell protocol"):
            verify(self.out)

    def test_variable_no_draws(self):
        config = Config(cell="variable", max_sites=2, device="cpu")
        with patch.object(Session, "model", new=object()):
            first = generate(PARENT, self.out, config=config)
        self.assertEqual(verify(self.out), first)
        self.assertEqual(first["counts"]["nominal_atom_evaluations"], 0)
        self.assertEqual(verify(self.out, extra_q=True)["extra_q"]["nonnegative"], 0)
        self.assertEqual(load(self.out / "extra-q.json")["groups"], [])
        self.assertEqual(load(self.out / "report.json"), first)

    def test_extra_wavevectors(self):
        from pusher.qscan import complement, probes, rational_points

        odd = complement()
        self.assertEqual(len(odd) * 2, 64**3 - 32**3)
        self.assertEqual(len(rational_points()), 337)
        self.assertTrue((np.mod(odd * 32, 1) != 0).any(axis=1).all())
        addr = (odd * 64).astype(int).T
        keys = np.ravel_multi_index(addr, (64, 64, 64))
        opposite = np.ravel_multi_index((-addr) % 64, (64, 64, 64))
        self.assertTrue((keys < opposite).all())
        self.assertEqual(len(np.unique(keys)), len(keys))
        for centers in [np.zeros((2, 3)), np.eye(3)[:2] / 32]:
            q = probes(centers)
            self.assertGreaterEqual(len(q), 551)
            self.assertFalse((np.mod(q * 32, 1) == 0).all(axis=1).any())
            np.testing.assert_array_equal(q, probes(centers))

    def test_refit_rejects_other_data(self):
        self.assertIn(fold("Al2O3"), range(5))
        with self.assertRaisesRegex(ValueError, "release"):
            train(PARENT, self.out, 1)
        for split in ("test", "validation", "reserved"):
            with self.assertRaisesRegex(ValueError, "training"):
                jobs(type("Release", (), {"split": split})())
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(TACE.is_file(), "Set TACE_CHECKPOINT for the variable-cell flow regression")
    def test_sample_refit(self):
        batch = generate(PARENT, self.out, config=self.cfg, proposals_only=True)
        self.assertEqual(len(batch["draws"]), 2)
        for draw in batch["draws"]:
            self.assertEqual(draw["network_evaluations"], 8)
        plan = load(self.out / "plan.json")
        self.assertEqual(plan["cell"], "variable")
        self.assertEqual(plan["checkpoint_sha256"], VARIABLE_JOINT_SHA)
        self.assertEqual(plan["selector_sha256"], VARIABLE_SELECTOR_SHA)
