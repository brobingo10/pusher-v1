"""Resolve additional commensurate waves from the same parent force constants."""
from dataclasses import replace
from itertools import batched, product
from math import gcd, lcm

import numpy as np
from ase.data import atomic_numbers

from pusher_model.budget import site_limit
from pusher_model.instability import FREQUENCY_FLOOR_THZ
from pusher_model.saddle_modes import catalog_from_arrays

# Fixed Pusher TACE release conversion from eV, Å and amu to THz.
THZ = 15.633302


def _points(grid, orders):
    for a in product(range(grid), repeat=3):
        if grid // gcd(grid, *a) in orders and a <= tuple(-x % grid for x in a):
            yield a


def _matrices(parent, points):
    """Phonopy C convention including the positions inside each unit cell."""
    g = parent["ifc_graph"]
    if g.get("already_multiplicity_weighted") is not True or "archive_phase_correction_fractional" in g:
        raise ValueError("Expected the TACE shortest-image IFC graph with weighted blocks")
    x = np.asarray(parent["geometry"]["fractional_coordinates"])
    n = len(x)
    mass = np.asarray(g["masses_amu"])
    i, j = (np.asarray(g[k]) for k in ("center", "neighbor"))
    phi = np.asarray(g["phi_eV_per_angstrom2"])
    if (mass.shape != (n,) or not np.isfinite(mass).all() or np.any(mass <= 0)
            or phi.shape != (len(i), 3, 3) or not np.isfinite(phi).all()
            or any(z.shape != i.shape or z.dtype.kind not in "iu" or (z < 0).any() or (z >= n).any()
                   for z in (i, j))):
        raise ValueError("Invalid parent IFCs or masses")
    # First collect all blocks having the same integer image. The remaining
    # basis-position phase is a diagonal unitary similarity transformation.
    images, idx = np.unique(np.asarray(g["image"]), axis=0, return_inverse=True)
    # The Fourier product also casts the real blocks to complex128.
    if len(images) * (3*n)**2 * (8 + 16) > CATALOG_BYTES:
        raise ValueError("Dense supplemental IFC blocks exceed the memory limit")
    blocks = np.zeros((len(images), n, n, 3, 3))
    np.add.at(blocks, (idx.reshape(-1), i, j), phi / np.sqrt(mass[i]*mass[j])[:, None, None])
    coeff = np.exp(2j*np.pi * (points @ images.T))
    raw = (coeff @ blocks.reshape(len(images), -1)).reshape(len(points), n, n, 3, 3)
    mat = raw.transpose(0, 1, 3, 2, 4).reshape(len(points), 3*n, 3*n)
    phase = np.repeat(np.exp(2j*np.pi * (points @ x.T)), 3, axis=1)
    mat *= phase.conj()[:, :, None] * phase[:, None, :]
    return .5 * (mat + mat.conj().swapaxes(-1, -2))


# Temporary Fourier products, conjugates and eigenvectors are complex128.
BATCH_BYTES = 64 << 20
CATALOG_BYTES = 256 << 20


def supplemental(parent, grid, orders, *, unstable_only=False):
    """Solve in bounded batches. The fallback only needs unstable representatives."""
    geometry = parent["geometry"]
    dim = 3 * len(geometry["species"])
    matrix_bytes = 16 * dim**2
    batch = BATCH_BYTES // (6 * matrix_bytes + 32 * len(parent["ifc_graph"]["image"]))
    if not batch:
        raise ValueError("One supplemental dynamical matrix exceeds the workspace limit")
    chunks = []
    retained = 0
    for addresses in batched(_points(grid, orders), batch):
        points = np.array(addresses, dtype=float) / grid
        w, v = np.linalg.eigh(_matrices(parent, points))
        if unstable_only:
            # The last-resort search inherits the primary frequency census.
            # Avoid keeping stable eigenvectors across the entire cubic grid.
            keep = THZ * np.sign(w[:, 0]) * np.sqrt(np.abs(w[:, 0])) < FREQUENCY_FLOOR_THZ
            if not keep.any():
                continue
            points, w, v = points[keep], w[keep], v[keep]
        retained += len(points) * (matrix_bytes * 4 + 1024 * dim)
        if retained > CATALOG_BYTES:
            raise ValueError("Supplemental catalog exceeds the memory limit. Reduce --max-sites.")
        chunks.append((points, w, v))
    if not chunks:
        if unstable_only:
            return None
        raise ValueError("No points of the requested periods")
    points, w, v = (np.concatenate(parts) for parts in zip(*chunks, strict=True))
    arrays = dict(
        mesh_0_grid=np.full(3, grid, dtype=int),
        mode_q_fractional=points,
        mode_frequencies_thz=THZ * np.sign(w) * np.sqrt(np.abs(w)),
        mode_eigenvectors=v,
        graph_to_primitive_site=np.arange(len(geometry["species"])),
        primitive_fractional=geometry["fractional_coordinates"],
        primitive_masses_amu=parent["ifc_graph"]["masses_amu"],
        primitive_lattice_rows_angstrom=np.array(geometry["lattice_columns_angstrom"]).T,
        primitive_atomic_numbers=[atomic_numbers[s] for s in geometry["species"]],
    )
    return catalog_from_arrays(geometry, arrays)


def with_thirds(parent, catalog, max_sites=48):
    """Add all feasible third/sixth periods to a primary 8³ catalog.

    Never use the presence of a supplemental archive to decide which q to try.
    Keep primary IDs unchanged. A common grid encodes addresses only. The
    spectral features and frequency census remain those of the primary mesh.
    """
    max_sites = site_limit(len(catalog.species), max_sites)
    orders = [k for k in (3, 6) if k * len(catalog.species) <= max_sites]
    if not orders:
        return catalog
    if any(not np.array_equal(m.mesh_grid, [8]*3) for m in catalog.modes):
        raise ValueError("Period extension expects a primary 8³ TACE catalog")
    extra = supplemental(parent, 6, orders)
    if (catalog.species != extra.species or not np.allclose(catalog.frac, extra.frac)
            or not np.allclose(catalog.lattice, extra.lattice)
            or catalog.modes and not np.allclose(catalog.modes[0].masses_amu,
                                                 parent["ifc_graph"]["masses_amu"])):
        raise ValueError("Mismatched parent and catalog for period extension")
    # A rare parent may have no tractable character on either mesh.
    # In that case resolve a uniform fifth/tenth-period fallback.
    denominator = lcm(6, 8)
    if not extra.modes and 5*len(catalog.species) <= max_sites:
        fits = any(8 // gcd(8, *np.rint(8*m.q).astype(int)) * len(catalog.species) <= max_sites
                   for m in catalog.modes)
        if not fits:
            fifths = [k for k in (5, 10) if k * len(catalog.species) <= max_sites]
            extra = supplemental(parent, 10, fifths)
            orders.extend(fifths)
            denominator = lcm(8, 10)
    grid = np.full(3, denominator, dtype=int)
    modes = tuple(replace(m, mesh_grid=grid) for m in catalog.modes + extra.modes)
    return replace(catalog, modes=modes, branches=catalog.branches + extra.branches,
                   coverage=dict(catalog.coverage, primary_modes=len(catalog.modes),
                                 supplemental_orders=orders, supplemental_modes=len(extra.modes)),
                   source_q=catalog.source_q + extra.source_q)


def inference_catalog(parent, catalog, max_sites):
    """Resolve rare saddles whose 8³, third/sixth and fifth/tenth grids are empty.

    Additional orders are tried only when the usual catalog is empty. Evaluate
    primitive orders in increasing size, stopping at the first viable one. The
    training and benchmark spectra never depend on a stored daughter or search.
    """
    max_sites = site_limit(len(catalog.species), max_sites)
    result = with_thirds(parent, catalog, max_sites)
    if result.modes:
        return result
    limit = max_sites // len(catalog.species)
    for period in range(7, limit + 1):
        if period in (8, 10):
            continue
        extra = supplemental(parent, period, [period], unstable_only=True)
        if extra is not None and extra.modes:
            return replace(extra, spectrum=catalog.spectrum,
                           coverage=dict(catalog.coverage, primary_modes=0, supplemental_orders=[period],
                                         supplemental_modes=len(extra.modes)))
    return result
