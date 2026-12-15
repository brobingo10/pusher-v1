import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from pusher_model.anharmonic import force_response

from anharmonic.probes import Query, harmonic_response, prepare_query, responses


class ProbeTests(unittest.TestCase):
    def test_ifcs_are_not_double_weighted(self):
        # Two periodic images already carry 1/2 multiplicity each.
        g = dict(
            center=[0, 0],
            neighbor=[1, 1],
            already_multiplicity_weighted=True,
            phi_eV_per_angstrom2=[np.eye(3) * 0.5, np.eye(3) * 0.5],
        )
        fields = np.arange(12).reshape(2, 2, 3).astype(float)
        y = harmonic_response(g, fields)
        np.testing.assert_equal(y[:, 0], -fields[:, 1])
        np.testing.assert_equal(y[:, 1], 0)
        with self.assertRaises(ValueError):
            harmonic_response(dict(g, already_multiplicity_weighted=False), fields)

    def test_signed_forces_and_rescaling(self):
        # F(v*a) = F0 + s*a + b*a² + c*a³. Baseline and orthogonal
        # components are nonzero, and force projection uses B^T/N.
        basis = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0], [-1.0, 0.0], [0.0, -2.0], [0.0, 0.0]])
        v = basis[:, 0].reshape(1, 2, 3)
        base = np.array([[0.0001, -0.0001, 0.0], [-0.0001, 0.0001, 0.0]])
        d2 = np.array([[2.0, -5.0, 0.3], [-2.0, 5.0, -0.3]])
        d3 = np.array([[-3.0, 2.0, 0.1], [3.0, -2.0, -0.1]])
        s = 0.6
        for a in (0.075, 0.05, 0.02):
            f = np.stack([base + v[0] * s * x + d2 * x**2 + d3 * x**3 for x in (a, -a)])
            for sign in (-1, 1):
                q = Query(np.array([[sign, 0.0]]), sign * v, np.array([a]), basis, sign * v * s, base)
                out = responses(q, f[::sign])
                np.testing.assert_allclose(out["pes_even"][0], np.array([2.0, -10.0]) * 0.075 / s, atol=1e-6)
                np.testing.assert_allclose(
                    out["pes_odd"][0], sign * np.array([-3.0, 4.0]) * 0.075**2 / s, atol=1e-6
                )
                computed = [sign * 0.0001, *((f[::sign] * sign * v).sum(2).mean(1))]
                scalar = force_response(*torch.tensor([a, s, *computed], dtype=torch.float64))
                np.testing.assert_allclose(out["pes_features"][0, :2], scalar.numpy() * [sign, 1], atol=1e-6)
                zero = np.stack([base + sign * v[0] * s * x for x in (a, -a)])
                np.testing.assert_allclose(responses(q, zero)["pes_features"], 0.0, atol=1e-6)
            with self.assertRaises(ValueError):
                responses(q, f[:1])
            with self.assertRaises(ValueError):
                responses(q, f * np.nan)

    def test_same_physical_ray_after_gauge_change(self):
        rng = np.random.default_rng(59)
        n = 7
        x = rng.normal(size=(n, 3, 3))
        x -= x.mean(0)
        q = np.linalg.qr(x.reshape(3 * n, 3))[0]
        graph = dict(
            center=list(range(n)),
            neighbor=list(range(n)),
            already_multiplicity_weighted=True,
            phi_eV_per_angstrom2=[-np.eye(3)] * n,
        )
        g = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)

        def get(q, mixed, ray_seed=None):
            cell = SimpleNamespace(
                root_masses=np.ones(n),
                _frame=np.eye(3),
                mass_bases=[q[:, :2], q[:, 2:]],
                conditioning=dict(ifc_graph=graph, site_forces_eV_per_angstrom=np.zeros((n, 3))),
            )
            b = torch.as_tensor(np.sqrt(n) * q)
            return prepare_query(cell, dict(groups=g, basis=b, dual=b.T / n), mixed=mixed, ray_seed=ray_seed)

        h = np.diag([1.0, 1.0, -1.0])
        h[:2, :2] = np.linalg.qr(rng.normal(size=(2, 2)))[0]
        for mixed in (True, False):
            a, b = get(q, mixed), get(q @ h, mixed)
            np.testing.assert_allclose(a.field, b.field, atol=1.0e-12)
            np.testing.assert_allclose(a.axis @ h, b.axis, atol=1.0e-12)
            np.testing.assert_allclose((a.field**2).sum(2).mean(1), 1.0, atol=1.0e-12)
            self.assertLessEqual((a.radius * np.linalg.norm(a.field, axis=-1).max(-1)).max(), 0.15000001)
        default, other = get(q, False), get(q, False, 78198)
        # Different Gaussian fields may yield nearly parallel physical rays.
        # Test the actual projection instead of imposing an angular separation.
        expected = q[:, :2].T @ np.random.default_rng(78198).standard_normal(3 * n)
        np.testing.assert_allclose(other.axis[0, :2], expected / np.linalg.norm(expected), atol=1.0e-12)
        self.assertFalse(np.allclose(abs(default.axis[0] @ other.axis[0]), 1.0, atol=1.0e-12, rtol=0))
        self.assertAlmostEqual(abs(default.axis[1] @ other.axis[1]), 1.0)

    def test_reject_invalid_split_before_access(self):
        from anharmonic.data import release

        with patch("anharmonic.data.Release", side_effect=AssertionError("must not open")):
            with self.assertRaises(ValueError):
                release("test")
