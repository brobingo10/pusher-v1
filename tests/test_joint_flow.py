"""Coordinate, equivariance and inference checks for the coefficient flow."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from pusher_model.joint_data import lift_target
from pusher_model.joint_flow import (
    JointFlow, JointVelocity, coordinates, decode_target, encode_target, matvec,
    pad_records, proposal_coefficients, source_coefficients, transport,
)


def fixture(n=4, ranks=(2, 1)):
    rng = np.random.default_rng(n)
    root = np.sqrt(np.arange(1, n+1))
    translation = (root[:, None, None] * np.eye(3)).reshape(n*3, 3)
    q = np.linalg.qr(np.c_[translation, rng.normal(size=(n*3, sum(ranks)))])[0][:, 3:]
    cart = q.reshape(n, 3, -1)/root[:, None, None]
    blocks = np.split(cart, np.cumsum(ranks)[:-1], axis=2)
    geometry = dict(fractional_coordinates=rng.random((n, 3)), lattice_columns_angstrom=np.eye(3)*5.)
    rows = np.array([[-2./(i+1), -4., 0, 0, 0, 1, k, 0., 1., .45] for i, k in enumerate(ranks)])
    return SimpleNamespace(root_masses=root, cartesian_bases=blocks, descriptors=rows,
                           conditioning=dict(geometry=geometry)), torch.tensor(rng.normal(size=(n, 64)))


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(78)
        self.model = JointVelocity().double()

    def test_projection_inverse_and_translations(self):
        cell, desc = fixture()
        row = coordinates(cell, desc)
        torch.testing.assert_close(row["dual"] @ row["basis"], torch.eye(3, dtype=torch.float64))
        torch.testing.assert_close(row["dual"] @ torch.randn(3, dtype=torch.float64).repeat(4),
                                   torch.zeros(3, dtype=torch.float64))
        x = torch.randn(20, 7, dtype=torch.float64)
        x[0].zero_()
        torch.testing.assert_close(decode_target(encode_target(x)), x)
        single = pad_records([row])
        y = proposal_coefficients(single, torch.tensor([[3., -4., 6.]], dtype=torch.float64))
        field = matvec(single["basis"], y).view(-1, 3)
        self.assertLessEqual(field.norm().item()/2, .250001)
        self.assertLessEqual(field.norm(dim=1).amax().item(), .500001)

    def test_rotated_degenerate_basis_sign_and_mode_permutation(self):
        cell, desc = fixture()
        a = pad_records([coordinates(cell, desc)])
        rotation = np.array([[.6, -.8], [.8, .6]])
        first, last = cell.cartesian_bases
        cell.cartesian_bases = [-last, first @ rotation]
        cell.descriptors = cell.descriptors[::-1]
        b = pad_records([coordinates(cell, desc)])
        start = torch.randn(1, 12, dtype=torch.float64)
        def field(batch):
            source = matvec(batch["dual"], start)
            return matvec(batch["basis"], transport(self.model, batch, source))
        torch.testing.assert_close(field(a), field(b), atol=1.e-10, rtol=1.e-10)

    def test_coupling_and_padding(self):
        rows = [coordinates(*fixture()), coordinates(*fixture(3, (1,)))]
        data = pad_records(rows)
        x = source_coefficients(data, torch.Generator().manual_seed(41)).requires_grad_()
        v = self.model(data, x, torch.tensor([.4, .7], dtype=x.dtype))
        jac = torch.autograd.grad(v[0, 2], x)[0]
        self.assertGreater(jac[0, :2].norm().item(), 1.e-6)
        self.assertEqual(float(jac[1].norm()), 0.)
        torch.testing.assert_close(v[1, 1:], torch.zeros_like(v[1, 1:]))
        one = self.model(pad_records(rows[1:]), x[1:, :1], torch.tensor([.7], dtype=x.dtype))
        torch.testing.assert_close(v[1:, :1], one)

    def test_mixed_batch_and_work(self):
        rows = [coordinates(*fixture()), coordinates(*fixture(3, (1,)))]
        ctx = SimpleNamespace(joint=pad_records(rows), site_counts=[4, 3], centered=lambda x: x)
        start = torch.randn(7, 3, dtype=torch.float64)*.01
        work = {}
        generator = SimpleNamespace(velocity=self.model)
        result = JointFlow.integrate(generator, ctx, start, work=work)
        self.assertEqual(work, {"network_evaluations": 8})
        for row, chunk, actual in zip(rows, start.split([4, 3]), result.split([4, 3]), strict=True):
            small = SimpleNamespace(joint=pad_records([row]), site_counts=[len(chunk)], centered=lambda x: x)
            torch.testing.assert_close(JointFlow.integrate(generator, small, chunk), actual)
            project = row["basis"] @ row["dual"]
            residual = torch.eye(project.shape[0], dtype=project.dtype) - project
            torch.testing.assert_close(residual @ actual.flatten(), .75**8 * (residual @ chunk.flatten()))

    def test_sheared_image_mapping(self):
        # (1,1,0) is periodic, (1,0,0) flips the sign.
        old = dict(generation_matrix=[[1,0,0],[1,2,0],[0,0,1]], source_site=[0,0],
                   source_image=[[0,0,0],[0,1,0]])
        new = dict(generation_matrix=np.diag([2,2,1]), source_site=[0]*4,
                   source_image=[[0,0,0],[0,1,0],[1,0,0],[1,1,0]])
        field = np.array([[1.,0,0], [-1.,0,0]])
        np.testing.assert_equal(lift_target(field, old, new), field[[0,1,1,0]])
        with self.assertRaisesRegex(ValueError, "not periodic"):
            lift_target(field, old, dict(new, generation_matrix=np.eye(3)))

    def test_shuffled_marginals_and_score(self):
        from evaluate_joint import score, shuffle_modes
        g = torch.tensor([[1., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 0.]])
        x = torch.arange(80.).reshape(20, 4)
        x[:, 3] = 0
        shuffled = shuffle_modes(x, g, torch.Generator().manual_seed(9))
        torch.testing.assert_close(shuffled.sort(0).values, x.sort(0).values)
        torch.testing.assert_close(shuffled[:, 1], shuffled[:, 0] + 1.)
        self.assertFalse(torch.equal(shuffled[:, 0] + 2., shuffled[:, 2]))
        self.assertEqual(score(torch.ones(4, 1), torch.tensor([3.])), 2.)
        self.assertEqual(score(torch.tensor([[0.], [2.]]), torch.tensor([1.])), 0.)

    def test_periodic_mean_removes_incompatible_distortion(self):
        from pusher_model.joint_data import periodic_average
        doubled = dict(generation_matrix=np.diag([2,1,1]), source_site=[0,0],
                       source_image=[[0,0,0],[1,0,0]])
        other = dict(generation_matrix=np.diag([1,2,1]), source_site=[0,0],
                     source_image=[[0,0,0],[0,1,0]])
        field = np.array([[1.,2.,0], [-1.,2.,0]])
        np.testing.assert_equal(periodic_average(field, doubled, doubled), field)
        np.testing.assert_equal(periodic_average(field, doubled, other), [[0,2,0], [0,2,0]])

    def test_source_draws_match_expected_second_moment(self):
        # Each subspace has total mean power 1/K for these equal-mass test axes.
        from pusher_model.flow_matching import FLOW_SETTINGS
        row = coordinates(*fixture())
        row["basis"] = 2.*torch.eye(12, dtype=torch.float64)[:, :3]
        row["dual"] = row["basis"].T / 4.
        batch = {k: v.expand(60000, *v.shape) for k, v in row.items()}
        c = source_coefficients(batch, torch.Generator().manual_seed(1))
        noise = (FLOW_SETTINGS["source_isotropic_rms_angstrom"] /
                 FLOW_SETTINGS["source_mode_rms_angstrom"])**2 / 12
        expected = torch.diag(c.new_tensor([.25, .25, .5]) + noise)
        torch.testing.assert_close(c.T @ c / len(c), expected, rtol=0., atol=.009)

    def test_cache_rejects_validation_records(self):
        from unittest.mock import patch
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from pusher_model.joint_flow import JOINT_SETTINGS
        from train_joint import examples
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(cache=Path(directory) / "validation.pt", snapshot="unused")
            torch.save(dict(settings=JOINT_SETTINGS, data={}, split="validation"), args.cache)
            with patch("train_joint.open_snapshot", return_value=nullcontext(SimpleNamespace(identity={}))):
                with self.assertRaisesRegex(ValueError, "Training cache"):
                    examples(args, "cpu")

    def test_folded_signed_coordinates_are_gauge_equivariant(self):
        self.model = JointVelocity(folded=True).double()
        self.test_rotated_degenerate_basis_sign_and_mode_permutation()
        self.test_coupling_and_padding()

    def test_checkpoint_protocol(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from pusher_model.inference import load_snapshot_flow
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            checkpoint = Path(__file__).resolve().parents[1] / "pusher_model/weights/pusher-tace-joint.pt"
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            state["joint_settings"]["max_rms_angstrom"] = 1.
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "Joint coefficient"):
                load_snapshot_flow(path, "unused")

    def test_mixed_batch_reports_signed_coordinates(self):
        rows = [coordinates(*fixture()), coordinates(*fixture(3, (1,)))]
        ctx = SimpleNamespace(joint=pad_records(rows), site_counts=[4, 3], centered=lambda x: x)
        x = torch.randn(7, 3, dtype=torch.float64)*.04
        trace = {}
        y = JointFlow.integrate(SimpleNamespace(velocity=self.model), ctx, x, coefficients=trace)
        self.assertEqual(set(trace), {"source", "decoded", "proposal"})
        self.assertEqual(trace["proposal"].shape, (2, 3))
        for i, (row, start, end) in enumerate(zip(rows, x.split([4, 3]), y.split([4, 3]), strict=True)):
            k = row["basis"].shape[-1]
            residual = start.flatten() - row["basis"] @ trace["source"][i, :k]
            expected = row["basis"] @ trace["proposal"][i, :k] + .75**8 * residual
            torch.testing.assert_close(end.flatten(), expected)

    def test_recombined_samples_preserve_blocks_and_use_distinct_donors(self):
        from experiments.controls import recombine
        g = torch.tensor([[1.,1.,0.,0.], [0.,0.,1.,0.], [0.,0.,0.,1.]])
        x = torch.arange(16.).reshape(4, 4)
        mixed, donors = recombine(x, g, 12)
        torch.testing.assert_close(mixed[:, :2], x[:, :2])
        for row in donors:
            self.assertEqual(len(set(row)), 3)
        for j, group in enumerate(g.bool()):
            np.testing.assert_array_equal(np.sort(donors[:, j]), np.arange(4))
            torch.testing.assert_close(mixed[:, group], x[donors[:, j]][:, group])
        with self.assertRaisesRegex(ValueError, "at least one draw per mode"):
            recombine(x[:2], g, 1)
