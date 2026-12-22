"""Small CPU crystals exercising translation checks and both signed-force paths."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from ase import Atoms
from ase.build import make_supercell
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list
from ase.units import GPa

from pusher import Config, evaluate, generate, mesh, reduction, verify
from pusher.artifacts import load, save, sha
from pusher.evaluation import group_candidates
from pusher.physics import atoms, geometry, geometry_sha256, properties
from pusher.runtime import Session
from pusher_model.release_geometry import _Geometries

PARENT = Path(__file__).resolve().parents[1] / "examples/mp-1256"


class Springs(Calculator):
    """Simple cubic lattice with harmonic nearest-neighbor vector springs."""

    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        i, vectors = neighbor_list("iD", atoms, 3.3)
        d = vectors - 3 * np.round(vectors / 3)
        f = np.zeros((len(atoms), 3))
        np.add.at(f, i, d)
        self.results = dict(energy=-len(atoms) + np.sum(d**2) / 4, forces=f, stress=np.zeros(6))


def draw_for(a):
    parent = a.copy()
    parent.positions[0, 0] += 0.1
    g, ref = geometry(a), geometry(parent)
    return dict(geometry=g, parent=ref, start_sha=geometry_sha256(g), parent_sha=geometry_sha256(ref))


def batch(calc, systems):
    for a in systems:
        a.calc = calc
    return [(a.get_potential_energy(), a.get_forces(), a.get_stress()) for a in systems]


class ReductionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "run"
        self.unit = Atoms("Al", cell=np.eye(3) * 3, pbc=True)
        self.large = make_supercell(self.unit, [[2, 1, 0], [0, 1, 0], [0, 0, 1]])

    def test_reconstruct_oblique_permuted_sites_and_preserve_distortion(self):
        # The displacement inside each repeat is a real low-symmetry motif.
        motif = Atoms(
            "AlSi",
            cell=[[3, 0, 0], [0.1, 4, 0], [0.2, 0.3, 5]],
            scaled_positions=[[0.99999, 0.12, 0.1], [0.48, 0.5, 0.51]],
            pbc=True,
        )
        a = make_supercell(motif, [[2, 1, 0], [0, 2, 1], [0, 0, 1]])[[2, 1, 7, 0, 6, 5, 4, 3]]
        _, small = reduction._proposals(a)[0]
        self.assertEqual(len(small), 2)
        matrix, mapping, error, rebuilt = reduction._reconstruct(a, small)
        self.assertLess(error, 1e-10)
        np.testing.assert_allclose(small.cell.array.T @ matrix, a.cell.array.T, atol=1e-10)
        np.testing.assert_array_equal(small.numbers[mapping], a.numbers)
        np.testing.assert_allclose(rebuilt.cell, a.cell, atol=1e-10)
        wrong = small.copy()
        wrong.numbers[:] = wrong.numbers[::-1]
        self.assertIsNone(reduction._reconstruct(a, wrong))
        wrong = small.copy()
        wrong.cell[0, 1] += 0.001
        self.assertIsNone(reduction._reconstruct(a, wrong))
        a.positions[0, 1] += 0.002
        self.assertIsNone(reduction._reconstruct(a, small))
        self.assertFalse(reduction._proposals(a))

    def test_alternating_displacements_retain_double_period(self):
        a = self.unit.repeat((4, 1, 1))
        a.positions[::2, 1] += 0.003
        _, primitive = reduction._proposals(a)[0]
        self.assertEqual(len(primitive), 2)
        self.assertIsNotNone(reduction._reconstruct(a, primitive))
        self.assertIsNone(reduction._reconstruct(a, self.unit))

    def test_reject_non_equivalent_single_points_and_replay_fallback(self):
        g = geometry(self.large)
        ref = dict(parent=draw_for(self.large)["parent"], energy_ev=-1.0)
        calc = Springs()
        rec = dict(geometry=g, converged=True, **properties(atoms(g, calc)))
        rec["forces_ev_a"][1][0] = rec["fmax_ev_a"] = 0.0004
        rec["stress_tensile_ev_a3"] = (np.eye(3) * 0.004 * GPa).tolist()
        for reason, energy, force, stress in [
            ("delta_ev_atom", -1.0001, 0, 0),
            ("delta_force_ev_a", -1, -0.0004, 0),
            ("delta_stress_gpa", -1, 0, -0.004),
            ("nonconverged", -1, 0.00051, 0),
            ("nonconverged", -1, 0, 0.011),
            ("invalid_observation", np.nan, 0, 0),
        ]:
            with self.subTest(reason=reason, force=force, stress=stress), TemporaryDirectory() as d:
                folder = Path(d)
                save(folder / "relaxed.json", rec)
                values = dict(
                    energy=energy, forces=np.array([[force, 0, 0]]), stress=np.eye(3) * stress * GPa
                )

                def calculate(*args, result=values, **kwargs):
                    calc.results = result.copy()

                with patch.object(calc, "calculate", side_effect=calculate):
                    chosen, info = reduction.select(folder, rec, ref, calc)
                self.assertEqual(info["reduction_reason"], reason)
                self.assertEqual(info["reduction_evaluations"], [1])
                self.assertEqual(chosen, rec)
                self.assertEqual(reduction.select(folder, rec, ref, None, checking=True), (chosen, info))
                self.assertEqual(reduction.verification_record(folder), rec)

    def test_backend_failure_leaves_primitive_trial_resumable(self):
        g = geometry(self.large)
        calc = Springs()
        rec = dict(geometry=g, converged=True, **properties(atoms(g, calc)))
        ref = dict(parent=draw_for(self.large)["parent"], energy_ev=-1.0)
        save(self.out / "relaxed.json", rec)
        for error in (torch.cuda.OutOfMemoryError, RuntimeError, ValueError):
            with patch("pusher.reduction.properties", side_effect=error("backend failed")):
                with self.assertRaisesRegex(error, "backend failed"):
                    reduction.select(self.out, rec, ref, calc)
            self.assertFalse((self.out / "reduction.json").exists())
        chosen, info = reduction.select(self.out, rec, ref, calc)
        self.assertEqual(info["reduction_reason"], "accepted")
        self.assertEqual(info["verification_sites"], 1)
        self.assertEqual(reduction.select(self.out, rec, ref, None, checking=True), (chosen, info))

    def test_only_smallest_converged_equivalent_wins(self):
        matches = _Geometries(match_supercells=False)
        single = matches.add(geometry(self.unit))
        self.large.positions[0, 1] += 0.003
        distorted = matches.add(geometry(self.large))
        self.assertFalse(matches.same(single, distorted))
        # Draw 0 reduced to the same cell as 2 and 3, but would require larger force cells.
        attempts = [
            dict(
                draw=0,
                geometry_sha256=single,
                sites=2,
                verification_sites=1,
                fmax=0.00001,
                status="candidate",
            ),
            dict(draw=1, geometry_sha256=single, sites=1, fmax=0, status="nonconverged"),
            dict(draw=2, geometry_sha256=single, sites=1, fmax=0.0004, status="candidate"),
            dict(draw=3, geometry_sha256=single, sites=1, fmax=0.0002, status="candidate"),
            dict(draw=4, geometry_sha256=distorted, sites=2, fmax=0.0001, status="candidate"),
        ]
        groups = group_candidates(attempts, matches)
        self.assertEqual([(g["rep"], g["members"]) for g in groups], [(3, [3, 2, 0]), (4, [4])])

    def test_tighter_period_survives_rejected_smaller_cell(self):
        # The 1-site proposal is within the geometric bound, but is higher in energy.
        a = self.unit.repeat((4, 1, 1))
        a.positions[::2, 1] += 0.0004
        g = geometry(a)
        ref = dict(parent=draw_for(a)["parent"], energy_ev=0.0)

        def obs(n):
            return dict(
                energy_ev=-n if n > 1 else -0.9,
                forces_ev_a=np.zeros((n, 3)).tolist(),
                stress_tensile_ev_a3=np.zeros((3, 3)).tolist(),
                fmax_ev_a=0.0,
            )

        rec = dict(geometry=g, converged=True, **obs(4))
        save(self.out / "relaxed.json", rec)
        with patch("pusher.reduction.properties", side_effect=lambda b: obs(len(b))):
            selected, info = reduction.select(self.out, rec, ref, Springs())
        self.assertEqual(info["reduction_evaluations"], [1, 2])
        self.assertEqual(info["verification_sites"], 2)
        self.assertEqual(info["reduction_reason"], "accepted")
        self.assertEqual(reduction.select(self.out, rec, ref, None, checking=True), (selected, info))

    def test_unfolded_grids_preserve_every_wavevector(self):
        h = np.array([[2, 1, 0], [0, 3, 0], [0, 0, 1]])
        n = 8
        q, half = mesh.grid_points(n, h)
        self.assertEqual(len(q), 6 * n**3)
        self.assertEqual(len(np.unique(q, axis=0)), len(q))
        self.assertEqual(half.sum(), 6 * (n // 2) ** 3)
        folded = n * q @ h
        np.testing.assert_allclose(folded, np.rint(folded), atol=1e-12)
        _, counts = np.unique(np.rint(folded).astype(int) % n, axis=0, return_counts=True)
        np.testing.assert_array_equal(counts, np.full(n**3, 6))
        # A minimum on a shifted grid must survive, with only Gamma translations removed.
        images = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [2, 0, 0], [-2, 0, 0]])
        blocks = np.array([0.5, -0.5, -0.5, 0.25, 0.25])[:, None, None] * np.eye(3)
        result = mesh._dense_grid(images, blocks, np.full(3, n), np.arange(3), 1.0, -0.1, expansion=h)
        freqs = mesh._frequencies(np.linalg.eigvalsh(mesh._direct(q, images, blocks)), 1.0)
        self.assertAlmostEqual(result["minimum_frequency_thz"], freqs[1:].min(), places=10)
        self.assertEqual(result["below_floor_modes"], (freqs[1:] < -0.1).sum())
        self.assertEqual(result["retained_modes"], 3 * len(q) - 3)

    def test_full_force_cells_exports_and_replay(self):
        draw = draw_for(self.large)
        for generator in ("flow", "lowk"):
            out = self.out / generator
            cfg = Config(generator=generator, device="cpu", samples=1)
            with patch("pusher.pipeline.sample", return_value=([draw.copy()], None)):
                generate(PARENT, out, config=cfg, proposals_only=True)
            with patch.object(Session, "calc", new=Springs()), patch("pusher.disjoint.forward", batch):
                report = evaluate(out, device="cpu")
            self.assertEqual(report["counts"]["strict"], 1)
            a = report["attempts"][0]
            self.assertEqual((a["sites"], a["verification_sites"], a["reduction_reason"]), (2, 1, "accepted"))
            self.assertAlmostEqual(a["relaxed_mev_atom"], -5.0)
            self.assertEqual(report["counts"]["nominal_calls"], 3 + 1 + 2 * (1 + 6))
            self.assertEqual(report["counts"]["nominal_atom_evaluations"], 6 + 1 + 2 + 6 * 2 * (27 + 64))
            loc = out / "evaluation/0"
            self.assertEqual(sha(loc / "relaxed.json"), a["relaxed_sha256"])
            self.assertEqual(len(load(loc / "relaxed.json")["geometry"]["species"]), 2)
            record = load(out / report["daughters"][0]["record"])
            self.assertEqual(len(record["geometry"]["species"]), 1)
            self.assertEqual(record["geometry_sha256"], a["geometry_sha256"])
            for c in load(loc / "verification.json")["cells"]:
                k = c["force_cell"]
                self.assertEqual(c["supercell_sites"], 2 * k**3)
                self.assertEqual(c["retained_modes"], 6 * 32**3 - 3)
                with np.load(loc / f"fc{k}/raw.npz") as ar:
                    self.assertEqual(ar["signed_forces_ev_a"].shape, (1, 3, 2, 2 * k**3, 3))
                    np.testing.assert_allclose(
                        ar["supercell_lattice_rows_angstrom"], self.large.cell.array * k, atol=1e-10
                    )
            self.assertEqual(verify(out), report)
            self.assertEqual(evaluate(out, device="cpu"), report)
            if generator == "lowk":
                extra = verify(out, extra_q=True)["extra_q"]["groups"][0]
                self.assertTrue(extra["nonnegative"])
                self.assertEqual(extra["cells"][0]["complement64"]["evaluations"], 64**3 - 32**3)
            proof = load(loc / "reduction.json")
            proof["trials"][0]["observation"]["energy_ev"] -= 0.01
            save(loc / "reduction.json", proof)
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                verify(out)
