"""Regression against 03's isolated sampler and independent, completed Portfolio arm."""

import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from ase import Atoms
from ase.io import write

from pusher import Config, evaluate, generate, mesh, verify
from pusher.artifacts import load, save, sha
from pusher.evaluation import measure
from pusher.mesh import decide
from pusher.physics import POLICY, PROTOCOL, qualify
from pusher.pipeline import _export, run_parent
from pusher.replay import replay
from pusher.runtime import Session
from pusher.structures import import_parent, read_crystal
from pusher.validation import parent_seed
from pusher_model.training_data import _splits, open_snapshot
from pusher_selector.sample import load_selector, screened_parent
from pusher_selector.schedule import schedule
from tests.test_reduction import Springs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/mp-1256"
FIXTURE = ROOT / "tests/fixtures"
TACE = Path(os.environ.get("TACE_CHECKPOINT", ROOT / "models/TACE-OAM-L.pt"))
SEED = 938678763914205859


class PipelineTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name) / "run"

    def test_checkpoint_hashes(self):
        for row in (ROOT / "models/SHA256SUMS").read_text().splitlines():
            digest, path = row.split()
            if path != "models/TACE-OAM-L.pt":
                self.assertEqual(sha(ROOT / path), digest, path)

    def test_read_crystals_and_subset(self):
        g = read_crystal(ROOT / "examples/POSCAR")
        self.assertEqual(g["species"], ["Ho", "Ga", "Ga"])
        self.assertEqual(len(read_crystal(ROOT / "examples/ZrIr.cif")["species"]), 2)
        with open_snapshot(ROOT / "examples/training.zip") as data:
            self.assertEqual(len(list(data.pairs("train"))), 6)
            self.assertEqual(len(list(data.pairs("validation"))), 1)
            self.assertFalse(data.splits["test"])

    def test_recursive_lineage_cannot_cross_splits(self):
        a = dict(branch="plus", parent_id="root", formula="A", split="train")
        b = dict(a, parent_id="residual", formula="B", split="validation", root_id="root")
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            _splits([a, b])

    def test_selector_and_parent_binding(self):
        self.assertEqual(parent_seed(29, DATA.name), SEED)
        parent, catalog, _ = import_parent(DATA, self.out)
        self.assertEqual(PROTOCOL, "07cbe9be7ea87e65c4e6a17f2dc03838f4c5317dab03479cc339203c014edda6")
        selector, _ = load_selector("portfolio")
        plan = schedule(selector, parent, catalog, seed=SEED)
        expected = load(FIXTURE / "cpu.json")["draws"]
        for draw, row in zip(plan.draws, expected, strict=True):
            cell = plan.cell(parent, draw)
            self.assertEqual(cell.selection, row["selection"])
            self.assertEqual(cell.conditioning["geometry"], row["parent"])
            self.assertAlmostEqual(draw.probability, row["probability"]["joint"], places=10)
        (self.out / "spectrum.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            screened_parent(self.out)

    def test_screen_protocol_and_invalid_controls(self):
        shutil.copytree(DATA, self.out)
        save(self.out / "protocol.json", dict(POLICY, frequency_floor_thz=-0.5))
        with self.assertRaisesRegex(ValueError, "protocol"):
            import_parent(self.out, self.out.parent / "new")
        for invalid in ({"samples": 0}, {"seed": -1}, {"temperature": float("nan")}, {"strategy": "other"}):
            with self.assertRaises(ValueError):
                Config(**invalid)

    def test_stable_parent_produces_no_daughters(self):
        screen = dict(decision="no_parent_instability", reason="no_parent_instability", cells=[])

        def stable(source, folder, session):
            save(folder / "parent/protocol.json", POLICY)
            save(folder / "parent/screen.json", screen)
            return None, None, screen

        with patch("pusher.pipeline._prepare", side_effect=stable), patch("pusher.pipeline.sample") as sample:
            report = generate(DATA, self.out, config=Config(device="cpu"))
            sample.assert_not_called()
        self.assertEqual(report["counts"]["proposed"], 0)
        self.assertEqual(report["daughters"], [])
        self.assertFalse((self.out / "stable").exists())

    def test_cpu_screen_does_not_bind_cuda_retry(self):
        with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
            generate(ROOT / "examples/POSCAR", self.out, config=Config(device="cpu"))
        self.assertFalse((self.out / "plan.json").exists())

    def test_raw_parent_verification_requires_the_original_relaxation(self):
        source = self.out.parent / "POSCAR"
        write(source, Atoms("Al", cell=3 * np.eye(3), pbc=True), format="vasp")
        session = Session(Config(device="cpu"))
        # Exercise the raw-input branch with a small deterministic ASE calculator.
        with (
            patch.object(session, "device", torch.device("cuda")),
            patch.object(Session, "runtime", new={"device": "cpu", "threads": 2}),
            patch.object(Session, "calc", new=Springs()),
            patch("pusher.pipeline.check_memory"),
            patch.object(session, "resources"),
        ):
            report = run_parent(source, self.out, session)
        self.assertEqual(verify(self.out), report)
        folder = self.out / "parent"
        for name in ("start.json", "trajectory.npz", "replay.json"):
            path = folder / name
            content = path.read_bytes()
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                verify(self.out)
            path.write_bytes(content)
        start = load(folder / "start.json")
        start["geometry"]["fractional_coordinates"][0][0] = 0.4
        save(folder / "start.json", start)
        with self.assertRaisesRegex(ValueError, "start disagrees"):
            verify(self.out)

    def test_site_cap_and_report_integrity(self):
        with patch.object(Session, "model", new=object()):
            report = generate(DATA, self.out, config=Config(device="cpu", max_sites=2))
        self.assertIn("site budget", report["reason"].lower())
        self.assertEqual(verify(self.out)["counts"]["strict"], 0)
        report["counts"]["strict"] = 1
        save(self.out / "report.json", report)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            verify(self.out)

    def test_tolerance_only_is_separate_from_strict(self):
        summary = load(FIXTURE / "summary.json")
        for group in summary["groups"]:
            group.update(strict=True, minima_thz=[0.01] * 4)
            i = str(group["rep"])
            save(
                self.out / "evaluation" / i / "relaxed.json", load(FIXTURE / "physical" / i / "relaxed.json")
            )
        summary["groups"][0].update(strict=False, minima_thz=[-0.01] * 4)
        daughters = _export(self.out, summary, checking=False)
        self.assertEqual(
            [d["cif"] for d in daughters], ["tolerance_only/daughter-003.cif", "stable/daughter-004.cif"]
        )
        self.assertFalse((self.out / "stable/daughter-003.cif").exists())
        self.assertEqual(daughters, _export(self.out, summary, checking=True))

    def test_physical_boundaries(self):
        def cell(f, half=None, force=0.001):
            return dict(
                max_force_ev_a=force,
                minimum_frequency_thz=f,
                half_mesh=dict(minimum_frequency_thz=f if half is None else half),
            )

        for cells, decision in [
            ([cell(-0.10), cell(-0.10)], "qualified"),
            ([cell(-0.10001), cell(-0.10)], "real_space_conflict"),
            ([cell(-0.11), cell(-0.11)], "real_space_instability"),
            ([cell(0.04), cell(0.061)], "inconclusive"),
            ([cell(-0.01, 0.02), cell(-0.01)], "inconclusive"),
            ([cell(0.01, 0.05), cell(0.01)], "qualified"),
            ([cell(0, force=0.00101), cell(0)], "nonstationary"),
        ]:
            self.assertEqual(decide(cells, "target", POLICY)[0], decision)
        self.assertEqual(decide([cell(-0.11), cell(-0.55)], "parent", POLICY)[0], "qualified")

    def test_original_relaxations_groups_and_phonons(self):
        # No CUDA or TACE needed. Rebuild both grids from the validator's signed forces,
        # replay all BFGS steps and independently solve all accepted q points in Phonopy.
        archived = load(FIXTURE / "summary.json")
        draws = load(FIXTURE / "cuda.json")["draws"]
        shutil.copytree(FIXTURE / "physical", self.out)
        for group in archived["groups"]:
            loc = self.out / str(group["rep"])
            evidence = load(loc / "verification.json")
            with patch.object(mesh, "_dense_grid", wraps=mesh._dense_grid) as solve:
                rebuilt = qualify(load(loc / "relaxed.json"), None, loc, "target")
            self.assertEqual(solve.call_count, 2)  # One transform per force cell.
            for a, b in zip(evidence["cells"], rebuilt["cells"], strict=True):
                for old, new in ((a, b), (a["half_mesh"], b["half_mesh"])):
                    self.assertAlmostEqual(
                        old["minimum_frequency_thz"], new["minimum_frequency_thz"], places=9
                    )
            self.assertEqual(rebuilt["decision"], evidence["decision"])
        result = measure(self.out, draws, None)
        self.assertEqual(result["attempts"], archived["attempts"])
        self.assertEqual(result["protocol"], archived["protocol"])
        for old, new in zip(archived["groups"], result["groups"], strict=True):
            self.assertEqual(old, {k: new[k] for k in old})
            self.assertTrue(new["strict"] and new["replay"]["full_grid"])
            self.assertLess(new["replay"]["max_delta_thz"], 2e-5)
        self.assertEqual([g["members"] for g in result["groups"]], [[2], [3, 0]])
        (self.out / "2/fc3/raw.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            replay(self.out / "2")

    def compare_flow(self, device):
        ref = load(FIXTURE / f"{device}.json")
        cfg = Config(
            generator="flow", cell="fixed", seed=SEED, device=device, threads=1, tace=TACE, max_sites=48
        )
        batch = generate(DATA, self.out, config=cfg, proposals_only=True)
        self.assertFalse((self.out / "stable").exists())
        for old, new in zip(ref["draws"], batch["draws"], strict=True):
            self.assertEqual(new["selection"], old["selection"])
            self.assertEqual(new["parent"], old["parent"])
            self.assertEqual(new["network_evaluations"], 8)
            for key in ("source_cartesian_angstrom", "final_cartesian_angstrom", "coefficient_basis"):
                np.testing.assert_allclose(new[key], old[key], atol=2e-6, rtol=1e-5)
            for key, value in old["joint_coefficients_angstrom"].items():
                np.testing.assert_allclose(
                    new["joint_coefficients_angstrom"][key], value, atol=2e-6, rtol=1e-5
                )
            np.testing.assert_allclose(
                new["geometry"]["fractional_coordinates"],
                old["geometry"]["fractional_coordinates"],
                atol=2e-6,
                rtol=0,
            )
        self.assertEqual(generate(DATA, self.out, config=cfg, proposals_only=True), batch)
        with patch.object(
            Session, "calc", new_callable=unittest.mock.PropertyMock, side_effect=RuntimeError("No CUDA")
        ):
            with self.assertRaisesRegex(RuntimeError, "No CUDA"):
                evaluate(self.out, device="cpu")
        self.assertFalse((self.out / "evaluation/inputs.json").exists())
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            generate(
                DATA,
                self.out,
                config=Config(generator="flow", cell="fixed", device=device, seed=1),
                proposals_only=True,
            )
        save(self.out / "draws.json", dict(batch, draws=[]))
        with self.assertRaisesRegex(ValueError, "changed after sampling"):
            evaluate(self.out, device="cpu")

    @unittest.skipUnless(TACE.is_file(), "Set TACE_CHECKPOINT for the native flow regression")
    def test_cpu_flow(self):
        self.compare_flow("cpu")

    @unittest.skipUnless(TACE.is_file() and torch.cuda.is_available(), "CUDA and TACE required")
    def test_cuda_flow(self):
        self.compare_flow("cuda")
