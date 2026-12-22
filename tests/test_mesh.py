"""Embedded mesh spectra, independent of the streamed address calculation."""

import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from pusher import mesh


class EmbeddedMeshTests(unittest.TestCase):
    def test_all_bands_in_coarse_order(self):
        rng = np.random.default_rng(1234)
        images = rng.integers(-5, 6, size=(13, 3))
        blocks = rng.normal(size=(13, 6, 6))
        rigid = np.array([0, 2, 4])
        n = 8
        eigvalsh = np.linalg.eigvalsh
        solved = []

        def record(matrix):
            values = eigvalsh(matrix)
            solved.append(values.reshape(-1, 6))
            return values

        for h, batch in (
            (None, 3),
            (np.diag([2, 2, 2]), 1),
            (np.array([[2, 1, 0], [0, 3, 0], [0, 0, 1]]), 3),
            (np.array([[1, 2, -1], [1, 2, 0], [2, 2, -1]]), 5),
        ):
            with self.subTest(expansion=h, batch=batch):
                solved.clear()
                # Force batches that split alternating rows, including empty slices.
                with (
                    patch.object(mesh, "BATCH_BYTES", batch * 3 * 16 * 6**2 * n),
                    patch.object(np.linalg, "eigvalsh", record),
                ):
                    result = mesh._dense_grid(
                        images,
                        blocks,
                        np.full(3, n),
                        rigid,
                        1.0,
                        -0.1,
                        False,
                        expansion=h,
                        half_grid=np.full(3, n // 2),
                    )
                fine, keep = mesh.grid_points(n, h)
                coarse, _ = mesh.grid_points(n // 2, h)
                freq = mesh._frequencies(np.concatenate(solved), 1.0)
                self.assertEqual(len(freq), len(fine))
                # Match all wavevectors by coordinates, without assuming a stride or offset order.
                lookup = {tuple(q.round(12)): i for i, q in enumerate(fine)}
                indices = [lookup[tuple(q.round(12))] for q in coarse]
                np.testing.assert_array_equal(np.sort(indices), np.flatnonzero(keep))
                for level, q, spectrum in (
                    (result, fine, freq),
                    (result["half_mesh"], coarse, freq[indices]),
                ):
                    direct = mesh._frequencies(eigvalsh(mesh._direct(q, images, blocks)), 1.0)
                    np.testing.assert_allclose(spectrum, direct, rtol=0, atol=1e-10)
                    digest = hashlib.sha256(spectrum.astype("<f8").tobytes()).hexdigest()
                    self.assertEqual(level["all_signed_frequencies_sha256"], digest)
                    self.assertEqual(level["q_points"], len(q))
                    self.assertEqual(level["retained_modes"], spectrum.size - 3)
                    self.assertEqual(level["gamma_translation_branches"], rigid.tolist())
                    spectrum[0, rigid] = np.inf
                    below = spectrum < -0.1
                    self.assertEqual(level["below_floor_modes"], below.sum())
                    self.assertEqual(level["below_floor_q_points"], below.any(axis=1).sum())
                    i, branch = np.unravel_index(spectrum.argmin(), spectrum.shape)
                    self.assertEqual(level["minimum_frequency_thz"], spectrum[i, branch])
                    self.assertEqual(level["minimum_branch"], branch)
                    np.testing.assert_allclose(level["minimum_q_fractional"], (q[i] + 0.5) % 1 - 0.5)
                    address = np.array(level["minimum_q_address"])
                    offset = level.get("minimum_q_offset", 0)
                    np.testing.assert_allclose((address + offset) / level["grid"], q[i])

    def test_only_rigid_gamma_modes_are_excluded(self):
        # A flat optical branch at Γ is retained. Equal minima select Γ on both grids.
        result = mesh._dense_grid(
            np.zeros((1, 3), int),
            np.diag([0, 0, 0, 0, 2, 3])[None],
            np.full(3, 32),
            np.arange(3),
            1.0,
            -0.1,
            False,
            half_grid=np.full(3, 16),
        )
        for level, n in ((result, 32), (result["half_mesh"], 16)):
            self.assertEqual(level["grid"], [n] * 3)
            self.assertEqual(level["q_points"], n**3)
            self.assertEqual(level["retained_modes"], 6 * n**3 - 3)
            self.assertEqual(level["minimum_q_address"], [0, 0, 0])
            self.assertEqual(level["minimum_branch"], 3)
            self.assertEqual(level["minimum_frequency_thz"], 0)
            self.assertNotIn("minimum_q_offset", level)
