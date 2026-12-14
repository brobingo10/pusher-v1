"""Optional completion of unstable blocks beyond the grids used for cell sampling."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import gcd, lcm

import numpy as np
from ase.data import atomic_numbers

from pusher_model.mode_schedule import folded_modes
from pusher_model.saddle_modes import catalog_from_arrays

from .catalog import THZ, _matrices
from .space import Space


@lru_cache(maxsize=4096)
def characters(key):
    """All distinct ± pairs of H^{-T}k modulo integers, in reduced fractions."""
    matrix = np.asarray(key)
    if matrix.shape != (9,) or matrix.dtype.kind not in "iu":
        raise ValueError("Expected an integer generation key")
    a, u, v, b, d, w, c, e, f = map(int, key)
    if u or v or w or min(a, d, f) < 1:
        raise ValueError("Expected a lower column Hermite basis")
    order = a*d*f
    # H.T is upper triangular, so the diagonal box represents Z^3/H.T Z^3.
    # Use adj(H.T) to retain exact phase residues even for sheared cells.
    seen = set()
    for i, j, k in product(range(a), range(d), range(f)):
        p = ((d*f*i-b*f*j+(b*e-c*d)*k) % order, (a*f*j-a*e*k) % order, (a*d*k) % order)
        if p <= tuple(-s % order for s in p):
            g = gcd(*p, order)
            seen.add(tuple(x//g for x in (*p, order)))
    if sum(1 if p[-1] <= 2 else 2 for p in seen) != order:
        raise ValueError("Incomplete reciprocal lattice")
    return tuple(sorted(seen))


def _resolve(parent, waves):
    """Evaluate only the extra q points of the chosen cells, without new forces."""
    geom = parent["geometry"]
    points = np.array([p[:3] for p in waves], dtype=float)/np.array([p[3] for p in waves])[:, None]
    eig, vectors = np.linalg.eigh(_matrices(parent, points))
    n = len(geom["species"])
    return catalog_from_arrays(geom, dict(
        mesh_0_grid=[lcm(*(p[3] for p in waves))]*3, mode_q_fractional=points,
        mode_frequencies_thz=THZ*np.sign(eig)*np.sqrt(np.abs(eig)), mode_eigenvectors=vectors,
        graph_to_primitive_site=np.arange(n), primitive_fractional=geom["fractional_coordinates"],
        primitive_masses_amu=parent["ifc_graph"]["masses_amu"],
        primitive_lattice_rows_angstrom=np.array(geom["lattice_columns_angstrom"]).T,
        primitive_atomic_numbers=[atomic_numbers[s] for s in geom["species"]]))


def resolve_folded(parent, plan):
    """Complete the conditional folded representation, with the cell law unchanged.

    Mixing e.g. orders 3 and 4 allows characters of order 12. Preserve all
    existing IDs and append new eigenspaces in order of first requested cell.
    No new q point affects cell probabilities or upstream sampling.
    """
    if not plan.folded:
        raise ValueError("Only a folded schedule admits deterministic completion")
    cat = plan.catalog
    known = set(Space.from_catalog(cat).waves)
    draws = []
    for draw in plan.draws:
        if draw.given_cell_probability != 1.:
            raise ValueError("Unexpected stochastic choice inside a folded cell")
        missing = [p for p in characters(draw.key) if p not in known]
        if missing:
            extra = _resolve(parent, missing)
            if (extra.species != cat.species or not np.allclose(cat.lattice, extra.lattice)
                    or not np.allclose(cat.frac, extra.frac)
                    or not np.allclose(parent["ifc_graph"]["masses_amu"], cat.modes[0].masses_amu)):
                raise ValueError("The force constants do not belong to this parent")
            known.update(missing)
            if extra.modes:
                cat = replace(cat, modes=cat.modes+extra.modes, branches=cat.branches+extra.branches,
                              source_q=cat.source_q+extra.source_q,
                              coverage=dict(cat.coverage, additional_folded_modes=(
                                  len(cat.modes)+len(extra.modes)-len(plan.catalog.modes))))
        ids = tuple(folded_modes(cat, draw.ids, plan.max_sites))
        draws.append(replace(draw, ids=ids))
    return replace(plan, catalog=cat, draws=draws)
