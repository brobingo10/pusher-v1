"""Force parity, training controls and per-draw conditioning in the radial flow."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pusher_model.anharmonic import PROBE_SETTINGS, force_response, measure_response, signed_forces
from pusher_model.flow_matching import generate_flow
from pusher_model.inference import load_snapshot_flow
from pusher_model.soft_mode_flow import RadialVelocity
from tests.test_tace_encoder import CHECKPOINT, ROOT, mode_cell


class ForceResponseTests(unittest.TestCase):
    def test_projected_force_polynomial_and_orientation(self):
        a = torch.tensor([.045, .075, .105], dtype=torch.float64)
        s, zero = torch.full_like(a, 2.), torch.full_like(a, .003)
        harmonic = force_response(a, s, zero, zero + s*a, zero - s*a)
        torch.testing.assert_close(harmonic, torch.zeros_like(harmonic))
        plus = zero + s*a + 4*a**2 - 12*a**3
        minus = zero - s*a + 4*a**2 + 12*a**3
        observed = force_response(a, s, zero, plus, minus)
        r = PROBE_SETTINGS["radius_angstrom"]
        expected = torch.asinh(torch.stack((4*r / s, -12*r**2 / s), 1))
        torch.testing.assert_close(observed, expected)
        reverse = force_response(a, s, -zero, -minus, -plus)
        torch.testing.assert_close(reverse, observed * a.new_tensor([-1., 1.]))

    def test_scan_uses_actual_matched_radius_and_per_site_forces(self):
        scan = [dict(amplitude_A=a, projected_force_ev_a=10*a)
                for a in [0., .1, -.05, -.2, .05, .2, -.1, .02, -.02]]
        self.assertEqual(signed_forces(scan, 5), (.05, .1, -.1))
        scan[-1]["amplitude_A"] = -.03
        with self.assertRaisesRegex(ValueError, "matched"):
            signed_forces(scan, 5)

    def test_memory_retry_keeps_each_capped_signed_displacement(self):
        cell = SimpleNamespace(root_masses=np.ones(9), conditioning={"geometry": {}},
                               displaced_frac=lambda field: field)
        direction = torch.zeros((9, 3))
        direction[0, 0] = 3.  # Unit RMS, limited to .05 Å by the per-site cap.
        seen = []

        def limited_memory(encoder, geometries, device):
            if len(geometries) > 1:
                raise torch.cuda.OutOfMemoryError()
            field = torch.as_tensor(geometries[0]["fractional_coordinates"]).float()
            seen.append(field)
            return field + field.square()

        with patch("pusher_model.anharmonic._probe_forces", side_effect=limited_memory):
            response = measure_response(None, [cell], direction, torch.ones(1), torch.zeros(1))
        torch.testing.assert_close(seen[0], .05 * direction)
        torch.testing.assert_close(seen[1], -.05 * direction)
        torch.testing.assert_close(response, torch.asinh(torch.tensor([[3 * .075, 0.]])))

    def test_ablation_is_blind_and_shared_initialization_is_unchanged(self):
        torch.manual_seed(13)
        base = RadialVelocity(descriptor_dim=3)
        torch.manual_seed(13)
        control = RadialVelocity(descriptor_dim=3, force_probes="masked")
        measured = RadialVelocity(descriptor_dim=3, force_probes="measured")
        measured.load_state_dict(control.state_dict())
        data = torch.randn(12, 13)
        clean = data.clone()
        base.fit_statistics(data[:, :-2])
        control.fit_statistics(data)
        measured.fit_statistics(data)
        self.assertTrue(torch.equal(data, clean))
        self.assertTrue(torch.equal(control.mean[-2:], torch.zeros(2)))
        radius, t = torch.rand(2, 12)
        target = base.radial(data[:, :-2], radius, t)
        torch.testing.assert_close(control.radial(data, radius, t), target)
        altered = data.clone()
        altered[:, -2:] += 10
        torch.testing.assert_close(control.radial(altered, radius, t), target)
        speed = measured.radial(data, radius, t)
        self.assertFalse(torch.allclose(speed, measured.radial(altered, radius, t)))
        speed.square().sum().backward()
        self.assertGreater(measured.response[0].weight.grad.norm().item(), 0.)

    def test_probe_convention_checked_before_loading_tace(self):
        state = torch.load(ROOT / "pusher_model/weights/pusher-tace-force-measured.pt", weights_only=True, map_location="cpu")
        state["plan"]["probes"]["force_response"]["features"].reverse()
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "inconsistent.pt"
            torch.save(state, filename)
            with self.assertRaisesRegex(ValueError, "probe settings"):
                load_snapshot_flow(filename, "unused")


@unittest.skipUnless(CHECKPOINT.is_file(), "Set TACE_CHECKPOINT to run TACE-OAM-L integration tests")
class OnlineForceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_fresh_probe_pair_per_draw_in_a_reused_mixed_batch(self):
        model = load_snapshot_flow(ROOT / "pusher_model/weights/pusher-tace-force-measured.pt", CHECKPOINT)
        cells = [mode_cell(), mode_cell(True)]
        ctx = model.encode(model.prepare_batch(cells), cells)
        source, _ = model.sample_source(ctx, cells, torch.Generator().manual_seed(7), np.random.default_rng(7))
        work = dict(network_evaluations=0)
        with patch.object(ctx, "probe", wraps=ctx.probe) as probe:
            first = model.integrate(ctx, source, work=work)
            second = model.integrate(ctx, -source, work=work)
            self.assertEqual(probe.call_count, 2)
            torch.testing.assert_close(probe.call_args_list[0].args[0], -probe.call_args_list[1].args[0])
        self.assertEqual(work, dict(network_evaluations=16, force_probe_evaluations=8))
        self.assertIsNone(ctx.draw_features)
        for field in (first, second):
            self.assertTrue(torch.isfinite(field).all())
            torch.testing.assert_close(ctx.centered(field), field)
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))

    @torch.inference_mode()
    def test_masked_generation_skips_displaced_readouts(self):
        model = load_snapshot_flow(ROOT / "pusher_model/weights/pusher-tace-force-masked.pt", CHECKPOINT)
        with patch.object(model.backbone.model, "forward", side_effect=AssertionError("unexpected readout")):
            emitted = generate_flow(model, mode_cell(True), np.random.default_rng(13))
        self.assertEqual(emitted["force_probe_evaluations"], 0)
        self.assertEqual(emitted["network_evaluations"], 8)
