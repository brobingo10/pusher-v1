from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from pusher_model.joint_flow import JOINT_SETTINGS

from anharmonic.bank import BASE, attach_probes, binding, digest
from anharmonic.data import MANIFEST, parent_order
from anharmonic.paths import centered, errors, projection
from anharmonic.probes import PES_KEYS
from anharmonic.sampling import solve_coefficients


def toy():
    base = {k: torch.zeros(2, 2, 2) for k in BASE}
    base["groups"] = torch.eye(2).expand(2, 2, 2)
    data = dict(snapshot="unit", manifest_sha256=MANIFEST, index="train", index_sha256="unit", physics={})
    cache = dict(
        split="train", folded=False, data=data, settings=JOINT_SETTINGS, labels=["a", "b"], tensors=base
    )
    tensors = {k: torch.zeros(2, 2, 2) for k in PES_KEYS}
    tensors["pes_mask"] = torch.ones(2, 2)
    return cache, dict(binding=binding(cache), tensors=tensors, bank_sha256=digest(tensors))


class ReuseTest(unittest.TestCase):
    def test_checked_inputs_no_mutation(self):
        a, b = toy()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "extra.pt"
            torch.save(b, path)
            out = attach_probes(a, path=path)
            self.assertEqual(set(out), set(BASE) | set(PES_KEYS))
            self.assertEqual(set(a["tensors"]), set(BASE))
            self.assertIs(out["basis"], a["tensors"]["basis"])
            with self.assertRaises(ValueError):
                attach_probes(dict(a, labels=["b", "a"]), path=path)
            with self.assertRaises(ValueError):
                attach_probes(dict(a, split="validation"), path=path)
            a["tensors"]["basis"][0, 1, 1] = 1
            with self.assertRaises(ValueError):
                attach_probes(a, path=path)
            a, _ = toy()
            b["tensors"]["pes_axis"][0, 0, 1] = 0.1
            torch.save(b, path)
            with self.assertRaises(ValueError):
                attach_probes(a, path=path)

    def test_order_and_shards(self):
        ids = [str(i) for i in range(35)]
        a, b = parent_order(29, ids), parent_order(29, reversed(ids))
        self.assertEqual(a, b)
        self.assertNotEqual(a, parent_order(47, ids))
        self.assertFalse(set(a[::2]) & set(a[1::2]))
        self.assertEqual(set(a[::2] + a[1::2]), set(ids))

    def test_state_validation(self):
        batch = dict(dual=torch.eye(3)[None], groups=torch.tensor([[[1.0, 1.0, 0.0]]]))
        ctx = SimpleNamespace(joint=batch, site_counts=[1])
        for bad in (
            torch.arange(3.0),
            torch.ones(1, 3),
            torch.zeros(1, 3, dtype=torch.float64),
            torch.full((1, 3), torch.nan),
        ):

            def broken(velocity, inputs, start, *, work, output=bad):
                return output

            with self.assertRaises(ValueError):
                solve_coefficients(None, ctx, torch.zeros(1, 3), broken)

    def test_projected_angles_and_mass_translation(self):
        m = np.array([1.0, 2.0, 3.0])
        x = np.arange(18, dtype=float).reshape(2, 3, 3)
        y = centered(x, m)
        np.testing.assert_allclose((y * m[None, :, None]).sum(1), 0.0)
        target = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        v = np.zeros_like(target)
        v[:, 1] = [3.0, 0.0, -1.0]
        draw = dict(coefficient_basis=target.reshape(9, 1))
        np.testing.assert_allclose(projection(draw, target + v, m), target)
        self.assertAlmostEqual(errors(target, v)["angle"], 90.0)
        self.assertAlmostEqual(errors(target, -2 * target)["amplitude_error"], 1.0)
        self.assertIsNone(errors(target, v * 0)["angle"])
