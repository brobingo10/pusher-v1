from types import SimpleNamespace
import unittest

import numpy as np

from pusher_model.mode_schedule import folded_modes, select_modes
from pusher_model.saddle_modes import generation_matrix


class FoldedTests(unittest.TestCase):
    def test_identical_period_lattice_and_extra_modes(self):
        points = [[.5,.5,0], [0,0,.5], [0,0,0], [.5,0,0], [.5,.5,.5], [0,0,.25], [0,0,0]]
        modes = [SimpleNamespace(q=np.array(q), mesh_grid=np.full(3, 8)) for q in points]
        catalog = SimpleNamespace(modes=modes, species=("Na", "Cl"))
        selected = select_modes(catalog, 16)
        self.assertEqual(selected, [0,1,2])
        full = folded_modes(catalog, selected, 16)
        self.assertEqual(full, [0,1,2,4,6])
        a, b = [generation_matrix(catalog, x, max_sites=16) for x in (selected, full)]
        np.testing.assert_array_equal(a, b)
        self.assertEqual(round(np.linalg.det(a)), 4)

    def test_incompatible_budget(self):
        modes = [SimpleNamespace(q=np.array([1/8,0,0]), mesh_grid=np.full(3,8))]
        catalog = SimpleNamespace(modes=modes, species=("Na", "Cl"))
        with self.assertRaisesRegex(ValueError, "site budget"):
            folded_modes(catalog, [0], 4)
