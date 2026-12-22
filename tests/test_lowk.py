"""LowK regressions use only Worker 10 validation records and synthetic checks."""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import PropertyMock, patch

import numpy as np
import torch

from pusher import Config, generate
from pusher.artifacts import load, sha
from pusher.cli import parser_for_cli
from pusher.disjoint import _Path
from pusher.evaluation import group_candidates, relax_one
from pusher.lowk import ranked_in_cell
from pusher.pipeline import _report
from pusher.runtime import SELECTOR_SHA, VARIABLE_SELECTOR, Session
from pusher.variable import CELL_ID
from pusher_model.release_geometry import _Geometries
from pusher_selector.policy import Draw
from pusher_selector.space import Space

FIXTURE = Path(__file__).parent / "fixtures/lowk"
PARENT = FIXTURE / "mp-1226757"


class LowKTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out"

    def test_cli_and_python_defaults(self):
        parser = parser_for_cli()
        for command in ["sample", "generate"]:
            args = parser.parse_args([command, str(PARENT), "--out", str(self.out)])
            self.assertEqual(Config(**{k: getattr(args, k) for k in Config.__dataclass_fields__}), Config())
        identity = Session(Config(device="cpu")).identity
        self.assertIsNone(identity["checkpoint_sha256"])
        self.assertEqual(identity["selector_sha256"], SELECTOR_SHA)
        self.assertEqual(identity["generator"], "lowk")
        self.assertEqual(identity["strategy"], "portfolio")
        self.assertEqual(identity["cell_protocol"], CELL_ID)
        self.assertEqual((identity["samples"], identity["max_sites"], Config().seed), (4, "auto", 29))
        self.assertEqual(Config(generator="flow", cell="fixed").seed, 13)
        with self.assertRaisesRegex(ValueError, "v1.0"):
            _ = Session(Config(selector=VARIABLE_SELECTOR, device="cpu")).identity
        for kw in [
            {"strategy": "learned"},
            {"checkpoint": Path("other.pt")},
            {"cell": "fixed"},
            {"parent_id": ""},
        ]:
            with self.assertRaises(ValueError):
                Config(**kw)

    def compare(self, device):
        config = Config(device=device, parent_id=PARENT.name, max_sites=48, tace=Path("absent.pt"))
        with (
            patch.object(Session, "model", new_callable=PropertyMock, side_effect=AssertionError),
            patch.object(Session, "calc", new_callable=PropertyMock, side_effect=AssertionError),
            patch("torch.load", side_effect=AssertionError("Unexpected model load")),
        ):
            actual = generate(PARENT, self.out, config=config, proposals_only=True)
        plan = load(self.out / "plan.json")
        self.assertEqual((plan["study_seed"], plan["seed"]), (29, 774051895913100365))
        ref = load(FIXTURE / f"{device}.json")
        for i, (old, x) in enumerate(zip(ref, actual["draws"], strict=True)):
            self.assertEqual(x["cif"], f"draw-{i + 1:03d}.cif")
            self.assertEqual({k: v for k, v in x.items() if k != "cif"}, old)
            self.assertEqual(x["network_evaluations"], 0)
            self.assertLess(x["projection_error"], 2e-6)
            self.assertEqual(x["soft_rms"], 0.1)
        self.assertEqual(ref[1]["top_k"], [58, 7, 17])
        self.assertEqual(ref[1]["selection"]["mode_ids"], [7, 17, 58])
        self.assertEqual(ref[2]["v1_ids"], [0, 7, 24])
        self.assertEqual(ref[2]["selection"]["mode_ids"], [0, 7, 17])

    def test_cpu_against_original_worker_code(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Original validation starts used CUDA")
    def test_cuda_against_archived_worker_draws(self):
        self.compare("cuda")

    def test_frequency_tie_and_smaller_minimal_cell(self):
        # Both Gamma modes rank ahead of the period-two mode. Keep the shared slot.
        space = Space(
            1,
            ((0, 0, 0, 1), (0, 0, 0, 1), (0, 0, 1, 2)),
            np.array([2.0, 2.0, 1.0]),
            None,
            None,
            None,
            None,
            1.0,
            1.0,
            1.0,
        )
        original = (1, 2)
        draw = Draw(space.key(original), original, 1.0, 1.0)
        eligible, ids = ranked_in_cell(space, draw)
        self.assertEqual(eligible, [0, 1, 2])
        self.assertEqual(ids, (1, 0))
        self.assertNotEqual(space.key(ids), draw.key)

    def test_archived_relaxations_and_deduplication(self):
        plan = load(FIXTURE / "plan.json")
        self.assertEqual(plan["arm"], "LowK")
        matches = _Geometries()
        attempts = []
        shutil.copytree(FIXTURE / "relaxation", self.out)
        for i, (draw, row) in enumerate(zip(load(FIXTURE / "cuda.json"), plan["rows"], strict=True)):
            loc = self.out / str(i)
            self.assertEqual(sha(loc / "reference.json"), row["reference_sha"])
            attempt = relax_one(loc, draw, i, None, matches, cell="variable")
            self.assertEqual(attempt["relaxed_sha256"], row["relaxed_sha"])
            self.assertEqual(attempt["geometry_sha256"], row["tag"])
            self.assertEqual(attempt["stress_gpa"], row["stress"])
            self.assertAlmostEqual(attempt["relaxed_mev_atom"], row["delta_mev"], places=10)
            for k in ("fmax", "steps", "status"):
                self.assertEqual(attempt[k], row[k])
            attempts.append(attempt)
        self.assertEqual(sum(a["steps"] for a in attempts), 653)
        self.assertEqual(attempts[0]["status"], "nonconverged")
        self.assertEqual(
            group_candidates(attempts, matches),
            [dict(rep=g["rep"], members=g["members"], geometry_sha256=g["tag"]) for g in plan["groups"]],
        )

    def test_interleaved_optimizers_resume_archived_paths(self):
        paths = []
        for i in (2, 3):
            d = FIXTURE / "relaxation" / str(i)
            folder = self.out / str(i)
            folder.mkdir(parents=True)
            g = load(d / "start.json")["geometry"]
            with np.load(d / "trajectory.npz", allow_pickle=False) as tr:
                arrays = {k: tr[k] for k in tr.files}
            paths.append((_Path(folder, g), arrays, g))
        for step in range(60):
            for state, tr, _ in paths:
                self.assertTrue(
                    state.advance(
                        tr["energy_ev"][step], tr["forces_ev_a"][step], tr["stress_tensile_ev_a3"][step]
                    )
                )
        for state, tr, g in paths:
            state.persist()
            restored = _Path(state.folder, g)
            self.assertEqual(restored.opt.nsteps, 60)
            np.testing.assert_allclose(restored.a.positions, tr["positions"][60], atol=1e-8, rtol=0)
            np.testing.assert_allclose(restored.a.cell.array, tr["lattice_rows"][60], atol=1e-8, rtol=0)

    def test_only_strict_groups_are_returned_as_lowk_daughters(self):
        archive = load(FIXTURE / "plan.json")
        shutil.copytree(FIXTURE / "relaxation", self.out / "evaluation")
        (self.out / "receipt.json").write_text("{}")
        groups = [
            dict(
                rep=g["rep"],
                members=g["members"],
                geometry_sha256=g["tag"],
                decision="qualified",
                force_cells=[3, 4],
                strict=i == 0,
                minima_thz=[0.1 if i == 0 else -0.01] * 4,
            )
            for i, g in enumerate(archive["groups"])
        ]
        summary = dict(
            groups=groups,
            cell="variable",
            attempts=[
                dict(steps=r["steps"], sites=r["n"], relaxed_mev_atom=r["delta_mev"]) for r in archive["rows"]
            ],
        )
        report = _report(
            self.out,
            dict(samples=4, cell="variable", generator="lowk"),
            dict(draws=load(FIXTURE / "cuda.json"), parent_decision="qualified", reason=None),
            summary,
            checking=False,
        )
        self.assertEqual([d["rep"] for d in report["daughters"]], [3])
        self.assertEqual([d["rep"] for d in report["tolerance_only"]], [2])
        self.assertEqual(report["counts"]["strict"], 1)
        self.assertEqual(report["counts"]["qualified"], 2)
        self.assertEqual(report["counts"]["strict_draws"], 2)
        self.assertFalse((self.out / "stable/daughter-003.cif").exists())
