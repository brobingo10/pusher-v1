"""Exact dual cells and off-grid instability completion."""
import unittest
from dataclasses import replace
from itertools import product

import numpy as np

from pusher_selector.catalog import supplemental, with_thirds
from pusher_selector.folding import characters, resolve_folded
from pusher_selector.policy import Draw
from pusher_selector.schedule import Schedule
from pusher_selector.space import Space, index


class FoldingTests(unittest.TestCase):
    def test_integer_residues(self):
        for key in ((1, 0, 0, 0, 1, 0, 0, 0, 1), (2, 0, 0, 1, 3, 0, 1, 0, 2),
                    (1, 0, 0, 5, 6, 0, 2, 1, 4), (2, 0, 0, 1, 4, 0, 2, 0, 3)):
            n = index(key)
            points = np.array(list(product(range(n), repeat=3)))
            valid = (points @ np.reshape(key, (3, 3)) % n == 0).all(1)
            expected = set(map(tuple, points[valid]))
            self.assertEqual(len(expected), n)
            actual = {tuple(s*i*(n//q) % n for i in (x, y, z))
                      for x, y, z, q in characters(key) for s in (-1, 1)}
            self.assertEqual(actual, expected)
        with self.assertRaises(ValueError):
            characters((1, 1, 0, 0, 1, 0, 0, 0, 1))

    def test_mixed_period(self):
        # Three degenerate unstable branches at every nonzero q along x.
        parent = dict(geometry=dict(species=["B"], fractional_coordinates=[[0., 0., 0.]],
                                    lattice_columns_angstrom=(np.eye(3)*3).tolist()),
                      q=None, generation_matrix=np.eye(3).tolist(),
                      ifc_graph=dict(center=[0]*3, neighbor=[0]*3, image=[[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
                                     phi_eV_per_angstrom2=np.array([-2., 1., 1.])[:, None, None]*np.eye(3),
                                     already_multiplicity_weighted=True, masses_amu=[10.8]))
        primary = supplemental(parent, 8, [2, 4, 8])
        catalog = with_thirds(parent, primary)
        space = Space.from_catalog(catalog)
        keys = [(n, 0, 0, 0, 1, 0, 0, 0, 1) for n in (12, 24, 4)]
        draws = [Draw(key, space.folded(key), .4, 1.) for key in keys]
        plan = Schedule(primary, catalog, draws, 48, True)
        result = resolve_folded(parent, plan)
        self.assertEqual([d.key for d in result.draws], keys)
        self.assertEqual([d.probability for d in result.draws], [.4]*3)
        self.assertEqual(result.draws[0].ids, resolve_folded(parent, replace(plan, draws=draws[:1])).draws[0].ids)
        self.assertEqual(result.draws, resolve_folded(parent, result).draws)
        self.assertEqual(result.draws[2], draws[2])
        self.assertEqual(len(result.draws[0].ids)-len(draws[0].ids), 2)
        for draw in result.draws:
            cell = result.cell(dict(parent, ifc_graph=None), draw)
            mass = np.concatenate(cell.mass_bases, axis=1)
            rank = 3*(index(draw.key)-1)
            self.assertEqual(mass.shape, (rank+3, rank))
            np.testing.assert_allclose(mass.T@mass, np.eye(rank), rtol=0, atol=1.e-10)
        with self.assertRaises(ValueError):
            resolve_folded(parent, replace(plan, folded=False))


if __name__ == "__main__":
    unittest.main()
