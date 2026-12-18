"""Fourier interpolation and force-cell agreement under the frozen TACE protocol."""

import hashlib
from itertools import product

import numpy as np
from ase.build.supercells import lattice_points_in_supercell

from pusher_model.daughter_physics import FREQ_FLOOR_THZ

from .progress import task

GAMMA_DEGENERACY_THZ = 1e-6


BATCH_BYTES = 16 * 1024**2


def _require(value, message):
    if not value:
        raise ValueError(message)


def _real(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real values with shape {shape}")
    return a.astype(np.float64, copy=False)


def _translation_projection(arrays, n):
    masses = _real(arrays["masses_amu"], (n,), "masses_amu")
    vec = np.asarray(arrays["gamma_eigenvectors"])
    if (
        np.any(masses <= 0)
        or vec.shape != (3 * n, 3 * n)
        or vec.dtype.kind not in "fc"
        or not np.isfinite(vec).all()
        or not np.allclose(vec.conj().T @ vec, np.eye(3 * n), atol=1e-5)
    ):
        raise ValueError(
            "Expected positive site masses and orthonormal mass-weighted Γ eigenvectors in columns"
        )
    translations = (np.sqrt(masses / masses.sum())[:, None, None] * np.eye(3)).reshape(3 * n, 3)
    return translations.T @ vec


def _gamma_translation_branches(freq, projection):
    """Identify three rigid dimensions even in a multiplet containing an optical zero."""
    near_zero = np.flatnonzero(np.abs(freq) <= abs(FREQ_FLOOR_THZ))
    ordered = near_zero[np.argsort(freq[near_zero], kind="stable")]
    rigid = []
    while len(ordered):
        length = int(np.searchsorted(freq[ordered], freq[ordered[0]] + GAMMA_DEGENERACY_THZ, side="right"))
        group, ordered = ordered[:length], ordered[length:]
        local = projection[:, group]
        power = np.linalg.svd(local, compute_uv=False) ** 2
        rank = int(np.count_nonzero(power >= 0.90))
        if rank:
            # Equal-frequency columns can rotate arbitrarily. Only the number removed
            # has physical meaning there. Keep representative branch IDs for the receipt.
            weight = np.sum(np.abs(local) ** 2, axis=0)
            rigid.extend(group[np.argsort(-weight, kind="stable")[:rank]])
    if len(rigid) != 3:
        raise ValueError("Inconclusive Γ translation overlaps or acoustic frequencies")
    return np.sort(np.asarray(rigid, dtype=int))


def _frequencies(squared, factor):
    return np.sign(squared) * np.sqrt(np.abs(squared)) * factor


def _hermitian(matrix):
    return (matrix + matrix.swapaxes(-1, -2).conj()) * 0.5


def _periodic_blocks(ph, raw, settings):
    """Reconstruct image-indexed mass-weighted IFCs in the integer-translation gauge."""
    unit, sc = ph.primitive, ph.supercell
    n, nsc = len(unit), len(sc)
    _require(
        np.array_equal(raw["ifc_supercell_matrix"], ph.supercell_matrix)
        and np.array_equal(raw["displaced_supercell_sites"], unit.p2s_map)
        and np.array_equal(raw["supercell_to_representative"], unit.s2p_map)
        and np.array_equal(raw["primitive_atomic_numbers"], unit.numbers)
        and np.array_equal(raw["primitive_masses_amu"], unit.masses)
        and np.array_equal(raw["supercell_atomic_numbers"], sc.numbers)
        and np.allclose(raw["supercell_fractional"], sc.scaled_positions, rtol=0, atol=1e-9)
        and np.allclose(raw["primitive_fractional"], unit.scaled_positions, rtol=0, atol=1e-9)
        and np.allclose(raw["primitive_lattice_rows_angstrom"], unit.cell, rtol=0, atol=1e-9)
        and np.allclose(raw["supercell_lattice_rows_angstrom"], sc.cell, rtol=0, atol=1e-9),
        "Saved IFC site, lattice or mass convention disagrees with the input geometry",
    )
    signed = raw["signed_forces_ev_a"]
    step = float(raw["displacement_angstrom"])
    _require(
        signed.shape == (n, 3, 2, nsc, 3)
        and np.isfinite(signed).all()
        and np.array_equal(raw["signs"], [-1, 1])
        and step == settings["displacement_angstrom"],
        "Invalid signed finite-difference forces",
    )
    unconditioned = ((signed[:, :, 0] - signed[:, :, 1]) / (2 * step)).transpose(0, 2, 1, 3)
    _require(
        np.allclose(unconditioned, raw["compact_fc_raw_ev_a2"], rtol=0, atol=1e-10), "Raw IFCs do not replay"
    )
    ph.force_constants = np.ascontiguousarray(unconditioned)
    ph.symmetrize_force_constants(level=2, show_drift=False)
    fc = raw["compact_fc_conditioned_ev_a2"]
    _require(
        fc.shape == (n, nsc, 3, 3) and np.allclose(ph.force_constants, fc, rtol=0, atol=1e-10),
        "Conditioned IFCs do not replay",
    )
    vectors, multi = unit.get_smallest_vectors()
    positions, masses = unit.scaled_positions, unit.masses
    dest = [unit.p2p_map[int(p)] for p in unit.s2p_map]
    blocks = {}
    for i in range(n):
        for k, j in enumerate(dest):
            multiplicity, first = multi[k, i]
            shifts = vectors[first : first + multiplicity] + positions[i] - positions[j]
            translations = np.rint(shifts).astype(np.int64)
            _require(
                multiplicity > 0 and np.allclose(shifts, translations, rtol=0, atol=1e-8),
                "A shortest IFC image is not a lattice translation",
            )
            block = fc[i, k] / (multiplicity * np.sqrt(masses[i] * masses[j]))
            for t in translations:
                key = tuple(map(int, t))
                if key not in blocks:
                    blocks[key] = np.zeros((3 * n, 3 * n))
                blocks[key][3 * i : 3 * i + 3, 3 * j : 3 * j + 3] += block
    keys = sorted(blocks)
    return np.asarray(keys, dtype=int), np.asarray([blocks[t] for t in keys])


def _direct(q, images, blocks):
    # Basis-position phases give a unitary diagonal similarity and only affect eigenvectors away from Gamma.
    phase = np.exp(2j * np.pi * np.asarray(q) @ images.T)
    return _hermitian((phase @ blocks.reshape(len(images), -1)).reshape(len(q), *blocks.shape[1:]))


def _gamma(images, blocks, masses, factor):
    square, vectors = np.linalg.eigh(_direct([[0.0, 0.0, 0.0]], images, blocks)[0])
    freq = _frequencies(square, factor)
    projection = _translation_projection(dict(masses_amu=masses, gamma_eigenvectors=vectors), len(masses))
    return freq, _gamma_translation_branches(freq, projection)


def grid_offsets(expansion):
    """A_orig = A_prim H. Unfold each original grid into det(H) shifted primitive grids.

    For row wavevectors the sampling condition is n q H integral. Therefore n q
    modulo one runs over the translations of H inverse, including zero exactly once.
    """
    if expansion is None:
        return np.zeros((1, 3))
    points = lattice_points_in_supercell(np.asarray(expansion, dtype=int))
    return np.unique(np.rint(points * len(points)).astype(int), axis=0) / len(points)


def grid_points(n, expansion):
    """Return unfolded primitive q points and membership in the embedded half grid."""
    addr = np.indices((n, n, n)).reshape(3, -1).T
    offsets = grid_offsets(expansion)
    q = (addr + offsets[:, None, :]).reshape(-1, 3) / n
    original = addr if expansion is None else np.rint(n * q @ expansion).astype(int)
    return q, (original % 2 == 0).all(axis=1)


def _dense_grid(images, blocks, grid, rigid, factor, floor, progress, expansion=None):
    """Transform one x plane and a bounded number of y rows at a time, covering every q and branch."""
    nx, ny, nz = map(int, grid)
    offsets = grid_offsets(expansion)
    count = len(offsets) * nx * ny * nz
    dim = blocks.shape[1]
    yvalues, yi = np.unique(images[:, 1] % ny, return_inverse=True)
    zi = images[:, 2] % nz
    xphase = np.exp((2j * np.pi / nx) * np.outer(np.arange(nx), images[:, 0] % nx))
    yphase = np.exp((2j * np.pi / ny) * np.outer(np.arange(ny), yvalues))
    batch = max(1, min(ny, BATCH_BYTES // (3 * 16 * dim**2 * nz)))
    minimum, argmin = np.inf, None
    negative_modes, unstable_q = 0, 0
    fingerprint = hashlib.sha256()
    with task(f"Phonon mesh · {nx}×{ny}×{nz}", count, detail=True) as advance:
        for offset, ix in product(offsets, range(nx)):
            if ix == 0:
                # A shift of the grid origin is a phase on each real-space image.
                phase = np.exp(2j * np.pi * (images @ (offset / grid)))
            yz = np.zeros((len(yvalues), nz, dim, dim), dtype=np.complex128)
            for t, (y, z) in enumerate(zip(yi, zi, strict=True)):
                yz[y, z] += (xphase[ix, t] * phase[t]) * blocks[t]
            for lo in range(0, ny, batch):
                hi = min(ny, lo + batch)
                ytransformed = (yphase[lo:hi] @ yz.reshape(len(yvalues), -1)).reshape(hi - lo, nz, dim, dim)
                dynamical = _hermitian(np.fft.ifft(ytransformed, axis=1, norm="forward"))
                freq = _frequencies(np.linalg.eigvalsh(dynamical), factor)
                _require(np.isfinite(freq).all(), "Nonfinite dense signed frequency")
                fingerprint.update(np.ascontiguousarray(freq, dtype="<f8").tobytes())
                if ix == 0 and lo == 0 and not offset.any():
                    freq[0, 0, rigid] = np.inf
                unstable = freq < floor
                negative_modes += int(unstable.sum())
                unstable_q += int(unstable.any(axis=-1).sum())
                iy, iz, branch = np.unravel_index(np.argmin(freq), freq.shape)
                value = float(freq[iy, iz, branch])
                if value < minimum:
                    minimum, argmin = value, (ix, int(iy + lo), int(iz), int(branch))
                    best_offset = offset
                advance((hi - lo) * nz)
    _require(argmin is not None and np.isfinite(minimum), "Dense grid has no retained branch")
    address = np.array(argmin[:3])
    q = ((address + best_offset + grid // 2) % grid - grid // 2) / grid
    return dict(
        grid=grid.tolist(),
        q_points=count,
        retained_modes=count * dim - 3,
        **({"minimum_q_offset": best_offset.tolist()} if expansion is not None else {}),
        gamma_translation_branches=rigid.tolist(),
        minimum_frequency_thz=minimum,
        minimum_q_address=address.tolist(),
        minimum_q_fractional=q.tolist(),
        minimum_branch=argmin[3],
        below_floor_modes=negative_modes,
        below_floor_q_points=unstable_q,
        all_signed_frequencies_sha256=fingerprint.hexdigest(),
    )


def decide(cells, role, policy, original_dense_qualified=True, conflict_only=False):
    """Return the physical decision and its reason in the registered order."""
    _require(
        role in ("parent", "target") and (not conflict_only or role == "target"),
        "Invalid role for range evaluation",
    )
    ineligible = role == "target" and (conflict_only or not original_dense_qualified)
    exclusion = "conflict_only_observation" if conflict_only else "original_target_not_dense_qualified"
    if len(cells) < 2:
        return ("ineligible", exclusion) if ineligible else ("pending", "missing_larger_force_cell")
    _require(len(cells) == 2, "The range study compares exactly two distinct force cells")
    if any(c["max_force_ev_a"] > policy["force_tolerance_ev_a"] for c in cells):
        return ("ineligible" if ineligible else "nonstationary"), "force_above_tolerance"
    floor, tol = policy["frequency_floor_thz"], policy["convergence_tolerance_thz"]
    f3, f4 = (c["minimum_frequency_thz"] for c in cells)
    if (f3 < floor) != (f4 < floor):
        return "real_space_conflict", "real_space_conflict"
    if ineligible:
        return "ineligible", exclusion
    if role == "parent":
        return (
            ("qualified", "stationary_saddle")
            if f3 < floor
            else ("no_parent_instability", "no_parent_instability")
        )
    if f3 < floor:
        return "real_space_instability", "real_space_instability"
    for c in cells:
        fine, half = c["minimum_frequency_thz"], c["half_mesh"]["minimum_frequency_thz"]
        if (fine < floor) != (half < floor) or (min(fine, half) < 0 and not half - tol <= fine <= half + tol):
            return "inconclusive", "half_full_mesh_convergence"
    if max(f3, f4) > min(f3, f4) + tol:
        return "inconclusive", "force_cell_minimum_convergence"
    return "qualified", "harmonically_stable_target"
