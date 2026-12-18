"""Physical equivalence checks use no phonon outcomes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.build import make_supercell

from pusher import Config, deduplication, evaluate, generate, reduction, verify
from pusher.artifacts import load, save
from pusher.physics import geometry, geometry_sha256
from pusher.runtime import Session
from tests.test_reduction import PARENT, Springs, draw_for


def candidate(i, a, *, original=None, energy=-2.0, fmax=0.0, reason="no_smaller_cell"):
    g = geometry(a)
    key = geometry_sha256(g)
    return (
        dict(
            draw=i,
            sites=original or len(a),
            verification_sites=len(a),
            geometry_sha256=key,
            reduction_reason=reason,
            fmax=fmax,
            stress_gpa=0.0,
            status="candidate",
        ),
        dict(
            geometry=g,
            geometry_sha256=key,
            energy_ev=energy * len(a),
            converged=True,
            fmax_ev_a=fmax,
            stress_tensile_ev_a3=np.zeros((3, 3)).tolist(),
        ),
    )


def compare(*entries):
    return deduplication.group([a for a, r in entries], {a["draw"]: r for a, r in entries})


class DeduplicationTests(unittest.TestCase):
    def setUp(self):
        self.unit = Atoms("Al", cell=np.eye(3) * 3, pbc=True)

    def test_cross_supercell_translation_permutation_and_rotation(self):
        base = Atoms(
            "NaCl",
            cell=[[4, 0, 0], [0.1, 5, 0], [0.3, 0.2, 6]],
            scaled_positions=[[0.9999, 0.1, 0.12], [0.3, 0.6, 0.42]],
            pbc=True,
        )
        a = make_supercell(base, [[2, 1, 0], [0, 1, 0], [0, 0, 1]])
        b = base.repeat((1, 3, 1))[::-1]
        b.positions += np.array([0.11, 1.2, -0.7])
        b.rotate(37, "z", rotate_cell=True)
        a.positions[0, 0] += 0.0018
        b.positions[0, 0] += 0.0018
        # Both fail the strict spglib reduction. Neither is an integer multiple of the other.
        self.assertFalse(reduction._proposals(a))
        self.assertFalse(reduction._proposals(b))
        groups, evidence = compare(candidate(0, b), candidate(1, a, fmax=0.0004))
        self.assertEqual([g["members"] for g in groups], [[1, 0]])
        self.assertEqual(groups[0]["geometry_sha256"], geometry_sha256(geometry(a)))
        self.assertEqual([x["comparison_sites"] for x in evidence["candidates"]], [2, 2])
        self.assertEqual(evidence["pairs"][0]["reason"], "equivalent")

    def test_guard_distortions_and_physical_disagreement(self):
        weak = self.unit.repeat((2, 1, 1))
        weak.positions[0, 0] += 0.003
        strained = self.unit.copy()
        strained.cell = np.diag([3.006, 3 / 1.002, 3])
        expanded = self.unit.copy()
        expanded.cell[1, 1] += 0.01
        for reason, other in [
            ("period", candidate(1, weak)),
            ("period", candidate(1, self.unit.repeat((2, 1, 1)), reason="delta_force_ev_a")),
            ("energy", candidate(1, self.unit, energy=-2.00002)),
            ("volume", candidate(1, expanded)),
            ("strain", candidate(1, strained)),
            ("period", candidate(1, Atoms("Si", cell=self.unit.cell, pbc=True))),
        ]:
            with self.subTest(reason=reason):
                groups, evidence = compare(candidate(0, self.unit), other)
                self.assertEqual(len(groups), 2)
                self.assertEqual(evidence["pairs"][0]["reason"], reason)
        base = Atoms("NaCl", cell=4 * np.eye(3), scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], pbc=True)
        shifted = base.copy()
        shifted.positions[1, 2] += 0.02
        groups, evidence = compare(candidate(0, base), candidate(1, shifted))
        self.assertEqual(len(groups), 2)
        self.assertEqual(evidence["pairs"][0]["reason"], "displacement")

    def test_nontransitive_matches_do_not_chain(self):
        center = candidate(0, self.unit)
        left = candidate(1, self.unit, fmax=0.0002, energy=-2.000008)
        right = candidate(2, self.unit, fmax=0.0002, energy=-1.999992)
        groups, evidence = compare(center, left, right)
        self.assertEqual([g["members"] for g in groups], [[0, 1], [2]])
        self.assertEqual((groups, evidence), compare(right, left, center))
        ignored = candidate(3, self.unit)
        ignored[0]["status"] = "nonconverged"
        self.assertEqual((groups, evidence), compare(ignored, left, right, center))
        ignored[0]["status"] = "candidate"
        ignored[1]["converged"] = False
        with self.assertRaises(ValueError):
            compare(center, ignored)

    def test_partial_reduction_preserves_an_earlier_rejection(self):
        doubled = self.unit.repeat((2, 1, 1))
        doubled.positions[0, 0] += 0.0004
        # A four-site cell failed its one-site single point and accepted two sites.
        partial = candidate(0, doubled, original=4, reason="accepted")
        partial[0].update(period_sites=1, reduction_evaluations=[1, 2])
        groups, evidence = compare(partial, candidate(1, self.unit))
        self.assertEqual(len(groups), 2)
        self.assertEqual(evidence["pairs"][0]["reason"], "period")

    def test_cost_depends_on_original_and_verified_sites(self):
        two = self.unit.repeat((2, 1, 1))
        two.positions[0, 1] += 0.0018
        groups, evidence = compare(
            candidate(0, self.unit, original=8, reason="accepted"), candidate(1, two, fmax=0.0004)
        )
        self.assertEqual([c["phonon_atoms"] for c in evidence["candidates"]], [2 + 546 * 8, 4 + 546 * 4])
        self.assertEqual([g["members"] for g in groups], [[1, 0]])

    def test_protocol_and_replay(self):
        draw = draw_for(self.unit.repeat((2, 1, 1)))
        with TemporaryDirectory() as d:
            out = Path(d)
            cfg = Config(device="cpu", generator="flow", samples=2)
            with patch("pusher.pipeline.sample", return_value=([draw.copy(), draw.copy()], None)):
                generate(PARENT, out, config=cfg, proposals_only=True)
            with patch.object(Session, "calc", new=Springs()):
                result = evaluate(out, device="cpu")
            self.assertEqual(result["deduplication_protocol"], deduplication.PROTOCOL)
            self.assertEqual(result["counts"]["representatives"], 1)
            self.assertEqual(result, verify(out))
            summary = out / "evaluation/summary.json"
            original = load(summary)
            changed = load(summary)
            changed["deduplication"]["pairs"][0]["reason"] = "energy"
            save(summary, changed)
            with self.assertRaisesRegex(ValueError, "summary disagrees"):
                verify(out)
            save(summary, original)
            path = out / "evaluation/inputs.json"
            save(path, dict(load(path), deduplication_protocol="other"))
            with self.assertRaisesRegex(ValueError, "another run"):
                verify(out)
