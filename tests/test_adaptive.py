"""Adaptive verification must never promote or discard a potential two-cell pass."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from ase import Atoms

from pusher import Config, disjoint, evaluate, generate, resume, verify
from pusher.artifacts import load, save
from pusher.mesh import decide
from pusher.physics import GAMMA_AMBIGUOUS, POLICY, qualify
from pusher.replay import replay
from pusher.results import publish, summary
from pusher.runtime import Session
from tests.test_reduction import PARENT, Springs, batch, draw_for


def measured(k, fine, half=None, force=0.001):
    return {
        "force_cell": k,
        "max_force_ev_a": force,
        "minimum_frequency_thz": fine,
        "half_mesh": {"minimum_frequency_thz": fine if half is None else half},
    }


class GateTests(unittest.TestCase):
    def test_veto_before_force_collection(self):
        for first, reason in [
            (measured(3, 0, force=0.00101), "force_above_tolerance"),
            (measured(3, -0.10001), "real_space_instability"),
            (measured(3, -0.10, -0.10001), "half_full_mesh_convergence"),
            (measured(3, -0.02001, 0), "half_full_mesh_convergence"),
        ]:
            with self.subTest(first=first), patch("pusher.physics.cell", return_value=first) as cell:
                collect = Mock()
                receipt = qualify({"converged": True}, None, Path(), "target", collect=collect)
                self.assertEqual(receipt["reason"], reason)
                self.assertEqual(receipt["skipped_force_cells"], [4])
                self.assertEqual(receipt["cells"], [first])
                collect.assert_called_once_with(Path(), {"converged": True}, None, sizes=(3,))
                cell.assert_called_once()
                self.assertEqual(decide([first], "target", POLICY)[0], "pending")

    def test_every_possible_pass_needs_the_full_protocol(self):
        events = []

        def collect(*args, sizes):
            events.append(("forces", *sizes))

        def cell(rec, calc, work, size, parent):
            events.append(("measure", size))
            return {3: first, 4: second}[size]

        for first, second, expected in [
            (measured(3, -0.1), measured(4, -0.1), "qualified"),
            (measured(3, -0.02, 0), measured(4, 0), "qualified"),
            (measured(3, 0, 0.2), measured(4, 0.02), "qualified"),
            (measured(3, 0.01), measured(4, -0.11), "real_space_conflict"),
            (measured(3, 0.01), measured(4, 0.031), "inconclusive"),
            (measured(3, 0.01), measured(4, -0.01, 0.02), "inconclusive"),
            (measured(3, 0.01), measured(4, 0.01, force=0.002), "nonstationary"),
        ]:
            events.clear()
            with self.subTest(first=first, second=second), patch("pusher.physics.cell", cell):
                result = qualify({"converged": True}, None, Path(), "target", collect=collect)
                self.assertEqual(result["decision"], expected)
                self.assertNotIn("skipped_force_cells", result)
                self.assertEqual(events, [("forces", 3), ("measure", 3), ("forces", 4), ("measure", 4)])
                self.assertEqual(decide([first], "target", POLICY, allow_veto=True)[0], "pending")

    def test_parent_and_legacy_still_measure_both(self):
        for role, first in [("parent", 0), ("parent", -0.3), ("target", -0.3)]:
            with patch("pusher.physics.cell", side_effect=[measured(3, first), measured(4, 0)]) as cell:
                result = qualify({"converged": True}, None, Path(), role, adaptive=role == "parent")
                self.assertEqual(cell.call_count, 2)
                self.assertEqual(
                    result["decision"], "real_space_conflict" if first else "no_parent_instability"
                )

    def test_gamma_ambiguity_and_unexpected_failure(self):
        for k in (3, 4):
            values = [measured(3, 0)] if k == 4 else []
            with (
                patch("pusher.physics.cell", side_effect=[*values, ValueError(GAMMA_AMBIGUOUS)]),
                patch("pusher.physics.gamma_diagnostic", return_value={"force_cell": k}),
            ):
                collect = Mock()
                result = qualify({"converged": True}, None, Path(), "target", collect=collect)
                self.assertEqual(collect.call_count, k - 2)
                self.assertEqual(result["completed_cells"], values)
                self.assertEqual(result["reason"], "gamma_translations")
                self.assertEqual(result.get("skipped_force_cells", []), [4] if k == 3 else [])
        with (
            patch("pusher.physics.cell", side_effect=ValueError("invalid forces")),
            self.assertRaisesRegex(ValueError, "invalid forces"),
        ):
            qualify({"converged": True}, None, Path(), "target")


class UnstableSprings(Springs):
    def calculate(self, *args, **kwargs):
        super().calculate(*args, **kwargs)
        # Only the 3³ force supercell has negative curvature. Full verification reports a conflict.
        if len(self.atoms) == 54:
            self.results["forces"] *= -1


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "run"
        self.loc = self.out / "evaluation/0"
        a = Atoms("Al", cell=np.eye(3) * 3, pbc=True).repeat((2, 1, 1))
        with patch("pusher.pipeline.sample", return_value=([draw_for(a)], None)):
            generate(PARENT, self.out, config=Config(samples=1, device="cpu"), proposals_only=True)
        self.enterContext(patch("pusher.disjoint.forward", batch))

    def test_unbatched_daughter_skips_large_cell(self):
        out = self.out.parent / "flow"
        draw = load(self.out / "draws.json")["draws"][0]
        with patch("pusher.pipeline.sample", return_value=([draw], None)):
            generate(
                PARENT, out, config=Config(generator="flow", samples=1, device="cpu"), proposals_only=True
            )
        with patch.object(Session, "calc", new=UnstableSprings()):
            report = evaluate(out, device="cpu")
        self.assertEqual(report["groups"][0]["force_cells"], [3])
        self.assertFalse((out / "evaluation/0/fc4").exists())
        self.assertEqual(verify(out), report)

    def test_ambiguous_gamma_has_diagnostic_without_minima(self):
        with (
            patch.object(Session, "calc", new=Springs()),
            patch("pusher.mesh._gamma_translation_branches", side_effect=ValueError(GAMMA_AMBIGUOUS)),
        ):
            report = evaluate(self.out, device="cpu")
            self.assertEqual(verify(self.out), report)
        group = report["groups"][0]
        self.assertEqual(group["force_cells"], [3])
        self.assertEqual(group["skipped_force_cells"], [4])
        self.assertFalse((self.loc / "fc4").exists())
        self.assertEqual(group["minima_thz"], [])
        row = publish(self.out, report)["rows"][1]
        self.assertEqual((row["stability"], row["reason"]), ("fc3_veto", "gamma_translations"))
        self.assertIsNone(row["min_frequency_thz"])
        self.assertIsNone(row["phonons"])
        with self.assertRaisesRegex(ValueError, "Cannot reproduce"):
            replay(self.loc)

    def test_veto_evidence_export_cost_and_replay(self):
        with patch.object(Session, "calc", new=UnstableSprings()):
            report = evaluate(self.out, device="cpu")
        (group,) = report["groups"]
        self.assertEqual(group["force_cells"], [3])
        self.assertEqual(group["skipped_force_cells"], [4])
        self.assertEqual(group["reason"], "real_space_instability")
        self.assertFalse(group["strict"] or group["replay"]["full_grid"])
        self.assertFalse((self.loc / "fc4").exists())
        self.assertEqual(report["counts"]["nominal_calls"], 3 + 1 + 7)
        self.assertEqual(report["counts"]["nominal_atom_evaluations"], 6 + 1 + 1 + 6 * 54)
        self.assertEqual(report["daughters"] + report["tolerance_only"], [])
        publish(self.out, report)
        row = summary(self.out)["rows"][1]
        self.assertEqual(row["stability"], "fc3_veto")
        self.assertLess(row["fc3_32_thz"], -0.1)
        self.assertIsNone(row["fc4_16_thz"])
        self.assertTrue((self.out / row["phonons"]).is_file())
        with (self.out / "summary.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f))[1]["fc4_32_thz"], "")
        self.assertEqual(resume(self.out), report)
        self.assertEqual(verify(self.out), report)
        self.assertEqual(evaluate(self.out, device="cpu"), report)

        path = self.loc / "verification.json"
        receipt = load(path)
        with self.assertRaises(ValueError):
            replay(self.loc, adaptive=False)
        for field in ({"decision": "qualified"}, {"reason": "other"}, {"skipped_force_cells": [3]}):
            save(path, dict(receipt, **field))
            with self.assertRaises(ValueError):
                replay(self.loc)
        receipt.pop("skipped_force_cells")
        save(path, receipt)
        with self.assertRaises(ValueError):
            replay(self.loc)
        save(path, dict(receipt, skipped_force_cells=[4]))
        (self.loc / "fc3/raw.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            verify(self.out)

    def test_resume_between_cells_and_reject_missing_four(self):
        forces = disjoint.forces

        def interrupt(*args, sizes):
            if sizes == (4,):
                raise KeyboardInterrupt
            forces(*args, sizes=sizes)

        with patch.object(Session, "calc", new=Springs()):
            with patch("pusher.disjoint.forces", interrupt), self.assertRaises(KeyboardInterrupt):
                evaluate(self.out, device="cpu")
            cost = load(self.loc / "fc3/cost.json")
            self.assertFalse((self.loc / "fc4").exists())
            with self.assertRaisesRegex(ValueError, "original environment"):
                resume(self.out, threads=3)
            report = resume(self.out)
        self.assertEqual(load(self.loc / "fc3/cost.json"), cost)
        self.assertEqual(report["counts"]["strict"], 1)
        path = self.loc / "verification.json"
        receipt = load(path)
        receipt.update(cells=receipt["cells"][:1], skipped_force_cells=[4])
        save(path, receipt)
        with self.assertRaises(ValueError):
            replay(self.loc)
        receipt.update(decision="real_space_instability", reason="real_space_instability")
        save(path, receipt)
        with self.assertRaisesRegex(ValueError, "Replayed decision"):
            replay(self.loc)

    def test_resume_from_signed_forces_needs_no_original_gpu(self):
        with patch.object(Session, "calc", new=Springs()):
            report = evaluate(self.out, device="cpu")
        inputs = self.out / "evaluation/inputs.json"
        record = load(inputs)
        record["runtime"].update(device="cuda:0", gpu="prior allocation")
        save(inputs, record)
        for name in ("report.json", "evaluation/summary.json", "evaluation/0/verification.json"):
            (self.out / name).unlink()
        with patch("pusher.pipeline.Session", side_effect=AssertionError("Unexpected device setup")):
            self.assertEqual(resume(self.out), report)
            self.assertEqual(verify(self.out), report)
        self.assertEqual(load(inputs), record)

    def test_resume_from_fc3_veto_never_asks_for_fc4_or_a_calculator(self):
        with patch.object(Session, "calc", new=UnstableSprings()):
            report = evaluate(self.out, device="cpu")
        for name in ("report.json", "evaluation/summary.json", "evaluation/0/verification.json"):
            (self.out / name).unlink()
        with patch("pusher.pipeline.Session", side_effect=AssertionError("Unexpected device setup")):
            self.assertEqual(resume(self.out), report)
        self.assertFalse((self.loc / "fc4").exists())

    def test_pre_adaptive_inputs_resume_and_verify_with_both_cells(self):
        with patch.object(Session, "calc", new=UnstableSprings()):
            with (
                patch("pusher.pipeline.measure", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                evaluate(self.out, device="cpu")
            path = self.out / "evaluation/inputs.json"
            inputs = load(path)
            inputs.pop("daughter_verification")
            save(path, inputs)
            report = resume(self.out)
        self.assertEqual(report["groups"][0]["decision"], "real_space_conflict")
        self.assertEqual(report["groups"][0]["force_cells"], [3, 4])
        self.assertNotIn("daughter_verification", report)
        self.assertEqual(verify(self.out), report)
