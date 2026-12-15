"""Optional real v1 + TACE CPU smoke test, on a shipped validation example."""

from __future__ import annotations

import gc
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from pusher.pipeline import _read_run, run_parent
from pusher.runtime import JOINT, Config, Session
from pusher_model.anharmonic import _probe_forces
from pusher_model.joint_flow import transport
from pusher_model.saddle_modes import prepare_mode_cell
from pusher_selector.sample import screened_parent

from anharmonic.cost import probe_cost
from anharmonic.data import ROOT, TACE, V1
from anharmonic.decompose import soft
from anharmonic.propose import assert_matched
from anharmonic.radial import RadialSession
from anharmonic.sampling import ConditionedSession, published_checkpoint


@unittest.skipUnless(os.getenv("PUSHER_LIVE") == "1", "set PUSHER_LIVE=1 for the real CPU encoder")
class PipelineTests(unittest.TestCase):
    def test_reuse_encoded_context_across_solvers(self):
        folder = V1 / "examples/mp-1256"
        parent, catalog, _ = screened_parent(folder)
        cells = [prepare_mode_cell(parent, catalog, mode_indices=ids, max_sites=48) for ids in ([0], [0, 5])]
        cfg = Config(device="cpu", checkpoint=published_checkpoint(), tace=TACE, strategy="portfolio")
        model = ConditionedSession(cfg).model
        with (
            torch.inference_mode(),
            patch("pusher.physics.fd._phonon", side_effect=AssertionError),
            patch("anharmonic.probes._probe_forces", wraps=_probe_forces) as measured,
        ):
            context = model.encode(model.prepare_batch(cells), cells)
            self.assertEqual(sum(len(a.args[1]) for a in measured.call_args_list), 6)
            measured.reset_mock()
            source, _ = model.sample_source(
                context, cells, torch.Generator().manual_seed(13), np.random.default_rng(13)
            )
            wa, wb = dict(parent_encoder_evaluations=1), dict(parent_encoder_evaluations=0)
            ca, cb = {}, {}
            expected = model.integrate(context, source, work=wa, coefficients=ca)
            current = model.integrate(context, source, work=wb, coefficients=cb, solver=transport)
            torch.testing.assert_close(current, expected, rtol=0, atol=0)
            torch.testing.assert_close(ca, cb, rtol=0, atol=0)
            self.assertEqual(wa["force_probe_evaluations"], 6)
            self.assertEqual(wb["force_probe_evaluations"], 0)
            self.assertTrue(wb["probe_cache_hit"])
            self.assertEqual(wb["network_evaluations"], 8)
            measured.assert_not_called()

    def test_sealed_starts_only(self):
        folder = V1 / "examples/mp-1256"
        models = ROOT / "models"
        with (
            TemporaryDirectory() as tmp,
            patch("pusher.pipeline.screen_parent", side_effect=AssertionError),
            patch("pusher.pipeline.measure", side_effect=AssertionError),
            patch("pusher.physics.fd._phonon", side_effect=AssertionError),
        ):
            baseline = None
            for name in ("v1", "masked", "pes", "mixed", "quartic", "estimated", "no-probes"):
                path = Path(tmp) / name
                f = (
                    JOINT
                    if name in ("v1", "quartic")
                    else models / ("joint-pes.pt" if name in ("pes", "no-probes") else f"joint-pes-{name}.pt")
                )
                cfg = Config(device="cpu", checkpoint=f, tace=TACE, seed=13, samples=1, strategy="portfolio")
                if name == "v1":
                    session = Session(cfg)
                elif name == "quartic":
                    session = RadialSession(cfg)
                else:
                    session = ConditionedSession(
                        cfg, control="no-probes" if name == "no-probes" else "measured"
                    )
                with patch("anharmonic.probes._probe_forces", wraps=_probe_forces) as measured:
                    draws = run_parent(folder, path, session, proposals_only=True)["draws"]
                plan, batch = _read_run(path)
                self.assertEqual(batch["draws"], draws)
                self.assertEqual(len(draws), 1)
                self.assertFalse((path / "evaluation").exists())
                calls = sum(len(a.args[1]) for a in measured.call_args_list)
                work = probe_cost(plan, draws)
                self.assertEqual(work["probes"], calls)
                self.assertEqual(work["networks"], 8)
                self.assertEqual(calls > 0, name in ("pes", "mixed", "quartic"))
                self.assertEqual(draws[0]["daughter_phonon_status"], "unassessed")
                if name == "v1":
                    baseline = draws
                assert_matched(draws, baseline)
                if name == "masked":
                    self.assertEqual(draws[0]["geometry"], baseline[0]["geometry"])
                u, v = soft(draws[0]), soft(baseline[0])
                self.assertLessEqual(np.linalg.norm(u) / np.sqrt(len(u)), 0.250001)
                self.assertLessEqual(np.linalg.norm(u, axis=1).max(), 0.500001)
                if name == "quartic":
                    np.testing.assert_allclose(u / np.linalg.norm(u), v / np.linalg.norm(v), atol=1.0e-6)
                print(name, "probe calls", calls)
                del session
                gc.collect()
