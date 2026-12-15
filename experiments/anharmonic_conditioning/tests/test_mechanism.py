import unittest

import numpy as np
import torch

from anharmonic.mechanism import amplitude_curve, equal_parent_weights, rotate_features
from anharmonic.metrics import scores
from anharmonic.shared import best_fixed_ray, rescale


class MechanismTests(unittest.TestCase):
    def test_calibration_uses_decoded_radii_and_equal_parents(self):
        weights = equal_parent_weights([{"parent": x} for x in "aaab"])
        np.testing.assert_allclose(weights, [1 / 6] * 3 + [1 / 2])
        batch = dict(
            target=torch.tensor([[0.15, -0.25, 0.4], [0.1, 0.1, -0.05]]),
            basis=torch.eye(3)[None].expand(2, 3, 3),
            groups=torch.tensor([[[1.0, 1, 0], [0, 0, 1]]]).expand(2, 2, 3),
        )
        samples = batch["target"][:, None].expand(2, 5, 3) * 0.5
        curve = amplitude_curve(samples, batch["target"], batch["groups"], grid=[0.5, 1.0, 2.0])
        torch.testing.assert_close(curve[:, 1], scores(samples, batch)["amplitude"])
        torch.testing.assert_close(curve[:, 2], torch.zeros(2))
        self.assertEqual(curve.argmin(1).tolist(), [2, 2])

    def test_rotation_preserves_padding_and_feature_bundles(self):
        features = torch.arange(24).view(1, 4, 6).expand(5, 4, 6)
        batch = dict(
            groups=torch.tensor([[[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]]]).expand(5, 4, 3),
            pes_features=features,
            pes_mask=torch.tensor([[1.0, 0, 1, 1]]).expand(5, 4),
            pes_even=torch.zeros(5, 4, 3),
            pes_odd=torch.zeros(5, 4, 3),
        )
        before = features.clone()
        changed = rotate_features(batch, 1)
        torch.testing.assert_close(changed["pes_features"], before[:, [3, 1, 0, 2]])
        torch.testing.assert_close(rotate_features(changed, 2)["pes_features"], before)
        torch.testing.assert_close(batch["pes_features"], before)
        for key in set(batch) - {"pes_features"}:
            self.assertIs(batch[key], changed[key])
        for offset in (0, 3):
            with self.assertRaises(ValueError):
                rotate_features(batch, offset)
        batch["pes_odd"][0, 0, 0] = 1
        with self.assertRaises(ValueError):
            rotate_features(batch, 1)

    def test_peak_limit_and_separate_ray_optima(self):
        # A displacement concentrated on one of nine sites hits the peak
        # bound at RMS 1/6. A target on the opposite ray needs zero length
        # to minimize the vector distance, despite nonzero target RMS.
        start = np.zeros((9, 3))
        start[0, 1] = 0.3
        goal = -3 * start
        bound = best_fixed_ray(start, goal)
        self.assertAlmostEqual(bound["v1_ray_limit"], 1 / 6)
        self.assertAlmostEqual(bound["fixed_ray_vector_error"], 0.3)
        self.assertAlmostEqual(bound["fixed_ray_amplitude_error"], 0.3 - 1 / 6)
        self.assertAlmostEqual(bound["rms_limit_error"], 0.05)
        draw = dict(
            coefficient_basis=start.reshape(-1, 1),
            joint_coefficients_angstrom={"decoded": [1], "proposal": [1]},
        )
        np.testing.assert_allclose(rescale(draw, 5), start * (5 / 3))
        np.testing.assert_allclose(rescale(draw, 0.2), start * 0.2)
