import unittest

import torch

from anharmonic.metrics import energy_score, scores


class MetricsTest(unittest.TestCase):
    def test_score(self):
        # Mean absolute deviation 2 minus half of the off-diagonal distance 4.
        x = torch.tensor([[[1.0], [5.0]]])
        self.assertEqual(energy_score(x, torch.tensor([[2.0]])).item(), 0.0)
        with self.assertRaises(ValueError):
            energy_score(x[:, :1], torch.tensor([[2.0]]))

    def test_zero_targets(self):
        batch = dict(
            groups=torch.eye(2).repeat(2, 1, 1),
            basis=torch.eye(3)[:, :2].repeat(2, 1, 1),
            target=torch.tensor([[0.0, 0.0], [0.2, 0.0]]),
        )
        draws = torch.tensor([[[0.2, 0.0], [0.2, 0.0]]]).repeat(2, 1, 1)
        out = scores(draws, batch)
        self.assertTrue(torch.isnan(out["direction"][0]))
        self.assertTrue(torch.isnan(out["composition"][0]))
        self.assertTrue(torch.isfinite(out["signed"]).all())
        self.assertEqual(out["amplitude"][1], 0.0)
        self.assertEqual(out["axis_cos"][1], 1.0)
        self.assertEqual(out["direction"][1], 0.0)
        self.assertAlmostEqual(out["rms"][0].item(), 0.2)
