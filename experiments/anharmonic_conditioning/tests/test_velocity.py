import unittest
from types import SimpleNamespace

import torch
from pusher_model.joint_flow import JointVelocity, transport

from anharmonic.sampling import solve_coefficients
from anharmonic.velocity import MIXED, VARIANTS, PESVelocity


def random_batch(mixed=False):
    torch.manual_seed(64)
    group = torch.tensor([[[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]).repeat(2, 1, 1)
    weights = torch.rand(2, 6)
    axis = torch.randn(2, 3, 4) * group
    mask = (group.sum(-1) > 0).float()
    if mixed:
        axis = axis.sum(1, keepdim=True)
        mask = torch.ones(2, 1)
    return dict(
        features=torch.randn(2, 3, 137),
        groups=group,
        weights=weights / weights.sum(-1, keepdim=True),
        bonds=torch.randn(2, 6, 4) * group.sum(1)[:, None],
        pes_axis=axis,
        pes_features=torch.randn(2, axis.shape[1], 6),
        pes_even=torch.randn_like(axis) * group.sum(1)[:, None] * mask[..., None],
        pes_odd=torch.randn_like(axis) * group.sum(1)[:, None] * mask[..., None],
        pes_mask=mask,
    )


class VelocityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_exact_mask_and_padding(self):
        batch = random_batch()
        t = torch.tensor([0.13, 0.42])
        z = torch.randn(2, 4)
        z[:, -1] = 0.0
        torch.manual_seed(19)
        ref = JointVelocity()
        ref.fit_statistics(batch)
        truth = ref(batch, z, t)
        for mode in VARIANTS:
            data = random_batch(mode in MIXED)
            # Keep static and bond inputs identical.
            torch.manual_seed(19)
            net = PESVelocity(variant=mode)
            net.fit_statistics(data)
            if mode == "masked":
                data = {k: (v * float("nan") if k.startswith("pes_") else v) for k, v in data.items()}
            else:
                measured = net(data, z, t)
                self.assertGreater((measured - truth).abs().max().item(), 1.0e-6)
                self.assertEqual(measured[:, -1].abs().sum(), 0.0)
                data["pes_mask"].zero_()
            torch.testing.assert_close(truth, net(data, z, t), rtol=0, atol=0)

    def test_gauge_and_ray_signs(self):
        for mode in VARIANTS:
            data = random_batch(mode in MIXED)
            net = PESVelocity(variant=mode)
            net.fit_statistics(data)
            rotation = torch.eye(4)
            rotation[:2, :2] = torch.linalg.qr(torch.randn(2, 2))[0]
            rotation[2, 2] = -1.0
            x = torch.randn(2, 4)
            x[:, -1] = 0.0
            t = torch.rand(2)
            ref = net(data, x, t)
            rotated = dict(data)
            for key in ("bonds", "pes_axis", "pes_even", "pes_odd"):
                rotated[key] = data[key] @ rotation
            torch.testing.assert_close(
                ref @ rotation, net(rotated, x @ rotation, t), atol=1.0e-6, rtol=1.0e-5
            )
            reversed_ray = {k: v.clone() for k, v in data.items()}
            for key in ("pes_axis", "pes_odd"):
                reversed_ray[key][:, 0].neg_()
            torch.testing.assert_close(ref, net(reversed_ray, x, t), atol=0, rtol=0)
            # Permute the two real mode blocks, without touching coefficient columns.
            permuted = dict(data)
            for key in ("groups", "features", "pes_axis", "pes_even", "pes_odd", "pes_mask", "pes_features"):
                if data[key].shape[1] == 3:
                    permuted[key] = data[key][:, [1, 0, 2]]
            torch.testing.assert_close(ref, net(permuted, x, t), atol=1.0e-6, rtol=1.0e-5)

    def test_solver_can_change_without_probe_or_noise_changes(self):
        batch = random_batch()
        batch["basis"] = torch.eye(6)[:, :4].repeat(2, 1, 1) * batch["groups"].sum(1)[:, None]
        batch["dual"] = batch["basis"].mT
        context = SimpleNamespace(site_counts=[2, 2], joint=batch, centered=lambda x: x)
        net = PESVelocity(variant="scaled_vector")
        net.fit_statistics(batch)
        seen = []

        def shortcut(velocity, data, source, *, work):
            seen.append(id(data["pes_axis"]))
            work["network_evaluations"] = 1
            return source + velocity(data, source, torch.zeros(len(source)))

        start = 0.02 * torch.randn(4, 3)
        a, b = {}, {}
        original = solve_coefficients(net, context, start, transport, work=a)
        fast = solve_coefficients(net, context, start, shortcut, work=b)
        self.assertEqual(seen, [id(context.joint["pes_axis"])])
        self.assertEqual(a["network_evaluations"], 8)
        self.assertEqual(b["network_evaluations"], 1)
        # Last site lies wholly outside the selected basis.
        torch.testing.assert_close(fast[1::2], 0.75**8 * start[1::2])
        torch.testing.assert_close(fast[1::2], original[1::2])
        self.assertTrue(torch.isfinite(fast).all())
