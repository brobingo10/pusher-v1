"""All-site signed displacements, symmetrized force constants and conditioning spectra."""

import json

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.stress import voigt_6_to_full_3x3_stress
from tqdm import tqdm

from pusher_model.daughter_physics import FREQ_FLOOR_THZ

from .artifacts import save as _json
from .artifacts import serialize as _serialize

COST_KEYS = ("force_calls", "phonon_calls", "relax_steps")


def _save_npz(path, arrays):
    _serialize(path, lambda f: np.savez_compressed(f, **arrays))


def _load_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}


class _Meter:
    """Write the count before invoking a backend, including calls interrupted by a failed job."""

    def __init__(self, directory, limit):
        self.path = directory / "cost.json"
        self.used = json.loads(self.path.read_text()) if self.path.exists() else dict.fromkeys(COST_KEYS, 0)
        self.limits = dict(limit or {})
        if set(self.limits) - set(COST_KEYS) or any(
            type(x) is not int or x < 0 for x in self.limits.values()
        ):
            raise ValueError("Calculation budget must contain nonnegative integer counts")

    def check(self, **counts):
        for k, count in counts.items():
            if k in self.limits and self.used[k] + count > self.limits[k]:
                raise ValueError(f"Calculation would exceed the {k} budget")

    def charge(self, key):
        self.check(**{key: 1})
        self.used[key] += 1
        _json(self.path, self.used)


def _atoms(geometry, masses, calc):
    return Atoms(
        geometry["species"],
        cell=np.asarray(geometry["lattice_columns_angstrom"]).T,
        scaled_positions=geometry["fractional_coordinates"],
        masses=masses,
        pbc=True,
        calculator=calc,
    )


def _array(a, shape, label):
    out = np.asarray(a, dtype=np.float64)
    if out.shape != shape or not np.isfinite(out).all():
        raise ValueError(f"Malformed or nonfinite {label}; expected {shape}")
    return out


def _baseline(geometry, masses, calc, file, meter):
    if file.is_file():
        return _load_npz(file)
    atoms = _atoms(geometry, masses, calc)
    meter.charge("force_calls")
    calc.calculate(atoms, properties=["energy", "forces", "stress"], system_changes=all_changes)
    results = calc.results
    stress = np.asarray(results["stress"])
    if stress.shape == (6,):
        stress = voigt_6_to_full_3x3_stress(stress)
    arrays = dict(
        energy_ev=_array(results["energy"], (), "energy"),
        forces_ev_a=_array(results["forces"], (len(atoms), 3), "forces"),
        stress_tensile_ev_a3=_array(stress, (3, 3), "ASE stress"),
        masses_amu=masses,
        lattice_columns_angstrom=np.array(geometry["lattice_columns_angstrom"]),
        fractional_coordinates=np.array(geometry["fractional_coordinates"]),
        atomic_numbers=atoms.numbers,
    )
    _save_npz(file, arrays)
    return arrays


def _phonon(geometry, masses, matrix, settings):
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    cell = PhonopyAtoms(
        symbols=geometry["species"],
        cell=np.asarray(geometry["lattice_columns_angstrom"]).T,
        masses=masses,
        scaled_positions=geometry["fractional_coordinates"],
    )
    ph = Phonopy(cell, matrix, primitive_matrix=np.eye(3), is_symmetry=False, symprec=1e-7, lang="C")
    ph.unit_conversion_factor = settings["unit_frequency_factor_thz"]
    return ph


def _site_order(geometry, ph):
    lattice = np.asarray(geometry["lattice_columns_angstrom"])
    g, p = np.asarray(geometry["fractional_coordinates"]), ph.primitive
    species = np.asarray(p.symbols)
    if len(p) != len(g) or not np.allclose(lattice.T, p.cell, atol=1e-8, rtol=0):
        raise ValueError("Phonopy changed the supplied primitive cell")
    order = []
    for s, symbol in zip(g, geometry["species"], strict=True):
        d = s - p.scaled_positions
        match = np.flatnonzero(
            (np.linalg.norm((d - np.rint(d)) @ lattice.T, axis=1) < 1e-7) & (species == symbol)
        )
        if len(match) != 1:
            raise ValueError("Cannot resolve the input sites in the Phonopy primitive")
        order.append(int(match[0]))
    if len(set(order)) != len(g):
        raise ValueError("Input and Phonopy sites do not map bijectively")
    return np.asarray(order)


def _signed_ifcs(ph, calc, directory, step, meter):
    n, nsc = len(ph.primitive), len(ph.supercell)
    directory.mkdir(exist_ok=True)
    raw_file = directory / "raw.npz"
    if raw_file.is_file():
        raw = _load_npz(raw_file)
        ph.force_constants = raw["compact_fc_conditioned_ev_a2"].copy()
        return raw_file
    files = [directory / f"force-{j:05d}.npy" for j in range(6 * n)]
    marker = directory / "started.json"
    meter.check(force_calls=sum(not f.is_file() for f in files), phonon_calls=int(not marker.is_file()))
    if not marker.is_file():
        meter.charge("phonon_calls")
        _json(marker, {"force_supercell_sites": nsc})
    signed = np.empty((n, 3, 2, nsc, 3))
    sc = ph.supercell
    completed = sum(path.is_file() for path in files)
    with tqdm(
        total=len(files), initial=completed, desc=f"IFCs ({nsc} atoms)", unit="force", mininterval=1
    ) as bar:
        for i, axis, s in np.ndindex(n, 3, 2):
            path = files[6 * i + 2 * axis + s]
            if path.is_file():
                array = np.load(path, allow_pickle=False)
            else:
                atoms = Atoms(
                    list(sc.symbols),
                    cell=sc.cell,
                    scaled_positions=sc.scaled_positions,
                    masses=sc.masses,
                    pbc=True,
                    calculator=calc,
                )
                atoms.positions[ph.primitive.p2s_map[i], axis] += (-step, step)[s]
                meter.charge("force_calls")
                forces = atoms.get_forces()
                array = _array(forces, (nsc, 3), "signed supercell forces")
                _serialize(path, lambda f: np.save(f, array, allow_pickle=False))
                bar.update()
            signed[i, axis, s] = _array(array, (nsc, 3), "signed supercell forces")
    raw_fc = ((signed[:, :, 0] - signed[:, :, 1]) / (2 * step)).transpose(0, 2, 1, 3).copy()
    ph.force_constants = raw_fc.copy()
    # Finite differences of float32 forces can slightly violate translation and
    # mixed-derivative symmetry. Save both original and symmetrized IFCs for replay.
    ph.symmetrize_force_constants(level=2, show_drift=False)
    _save_npz(
        raw_file,
        dict(
            signed_forces_ev_a=signed,
            signs=np.array([-1, 1]),
            displacement_angstrom=step,
            displaced_supercell_sites=ph.primitive.p2s_map,
            compact_fc_raw_ev_a2=raw_fc,
            compact_fc_conditioned_ev_a2=ph.force_constants,
            ifc_supercell_matrix=ph.supercell_matrix,
            supercell_to_representative=ph.primitive.s2p_map,
            supercell_lattice_rows_angstrom=sc.cell,
            supercell_fractional=sc.scaled_positions,
            supercell_atomic_numbers=sc.numbers,
            primitive_fractional=ph.primitive.scaled_positions,
            primitive_masses_amu=ph.primitive.masses,
            primitive_atomic_numbers=ph.primitive.numbers,
            primitive_lattice_rows_angstrom=ph.primitive.cell,
        ),
    )
    # The committed raw archive now contains these same arrays. Interrupted jobs
    # retain their individual responses up to this point.
    for file in files:
        file.unlink(missing_ok=True)
    return raw_file


def _mesh(ph, grid):
    ph.init_mesh(grid, is_gamma_center=True, is_time_reversal=True, with_eigenvectors=False)
    q = ph.mesh.qpoints.copy()
    weights = ph.mesh.weights.copy()
    dim = 3 * len(ph.primitive)
    freq = np.empty((len(q), dim))
    chunk = max(1, min(256, (16 * 1024**2) // (16 * dim * dim)))
    with tqdm(
        total=len(q),
        desc=f"Phonons {tuple(map(int, grid))}",
        unit="q",
        mininterval=1,
        disable=len(q) <= chunk,
    ) as bar:
        for i in range(0, len(q), chunk):
            points = q[i : i + chunk]
            freq[i : i + len(points)] = _array(
                ph.run_qpoints(points).frequencies, (len(points), dim), "mesh frequencies"
            )
            bar.update(len(points))
    return {"grid": grid, "q_fractional": q, "weights": weights, "frequencies_thz": freq}


def _image_graph(ph, geometry, order, masses):
    """Specialize Phase 1 shortest-image expansion to an identity primitive transform."""
    p = ph.primitive
    graph_frac = np.asarray(geometry["fractional_coordinates"])
    inv = np.argsort(order)
    sv, multi = p.get_smallest_vectors()
    dest = np.asarray([p.p2p_map[int(rep)] for rep in p.s2p_map])
    fc = ph.force_constants
    if fc.shape[0] == len(ph.supercell) and len(ph.supercell) != len(p):
        fc = fc[p.p2s_map]
    centers, neighbors, images, blocks, mult = [], [], [], [], []
    for i, src in enumerate(order):
        for k, j in enumerate(dest):
            block = fc[src, k]
            if not block.any():
                continue
            m, first = multi[k, src]
            for vec in sv[first : first + m]:
                neighbor = int(inv[j])
                image = np.rint(vec - graph_frac[neighbor] + graph_frac[i]).astype(int)
                if not np.allclose(graph_frac[neighbor] + image - graph_frac[i], vec, rtol=0, atol=1e-8):
                    raise ValueError("Nonintegral shortest-vector periodic image")
                centers.append(i)
                neighbors.append(neighbor)
                images.append(image.tolist())
                blocks.append((block / m).tolist())
                mult.append(int(m))
    result = dict(
        center=centers,
        neighbor=neighbors,
        image=images,
        multiplicity=mult,
        phi_eV_per_angstrom2=blocks,
        masses_amu=masses.tolist(),
        already_multiplicity_weighted=True,
    )
    # Independent off-grid comparison catches transpose, image and double-weighting errors.
    test_q = np.array([0.173, 0.219, 0.071])
    native = ph.run_qpoints([test_q], with_dynamical_matrices=True).dynamical_matrices[0]
    axes = (3 * order[:, None] + np.arange(3)).ravel()
    mat = np.zeros((len(p), len(p), 3, 3), dtype=complex)
    if centers:
        i, j = np.asarray(centers), np.asarray(neighbors)
        v = graph_frac[j] + np.asarray(images) - graph_frac[i]
        weight = np.exp(2j * np.pi * (v @ test_q)) / np.sqrt(masses[i] * masses[j])
        np.add.at(mat, (i, j), np.asarray(blocks) * weight[:, None, None])
    reconstructed = mat.transpose(0, 2, 1, 3).reshape(3 * len(p), 3 * len(p))
    if not np.allclose(reconstructed, native[np.ix_(axes, axes)], rtol=1e-6, atol=1e-7):
        raise ValueError("Serialized parent IFCs disagree with the native off-grid dynamical matrix")
    return result


def _parent_outputs(geometry, masses, baseline, ph, order, mesh, rigid, directory, ident, protocol):
    graph = _image_graph(ph, geometry, order, masses)
    raw = dict(
        geometry=geometry,
        q=None,
        generation_matrix=np.eye(3, dtype=int).tolist(),
        site_forces_eV_per_angstrom=baseline["forces_ev_a"].tolist(),
        ifc_graph=graph,
    )
    p = ph.primitive
    q, freq = mesh["q_fractional"], mesh["frequencies_thz"]
    gamma = np.all(np.isclose(q, np.rint(q), atol=1e-8, rtol=0), axis=1)
    eligible = freq < FREQ_FLOOR_THZ
    eligible[np.ix_(gamma, rigid)] = False
    indices = np.flatnonzero(eligible.any(1) | gamma)
    points = q[indices]
    n = 3 * len(order)
    work = directory / "eig-work.npy"
    try:
        eigs = np.lib.format.open_memmap(work, mode="w+", dtype=np.complex128, shape=(len(points), n, n))
        chunk = max(1, min(128, 16 * 1024**2 // (16 * n * n)))
        with tqdm(
            total=len(points),
            desc="Parent eigenvectors",
            unit="q",
            mininterval=1,
            disable=len(points) <= chunk,
        ) as bar:
            for i in range(0, len(points), chunk):
                qq = points[i : i + chunk]
                solved = ph.run_qpoints(qq, with_eigenvectors=True)
                if not np.isfinite(solved.eigenvectors).all() or not np.allclose(
                    solved.frequencies, freq[indices[i : i + len(qq)]], rtol=0, atol=5e-6
                ):
                    raise ValueError("Parent eigenvectors and complete reported mesh disagree")
                eigs[i : i + len(qq)] = solved.eigenvectors
                bar.update(len(qq))
        _save_npz(
            directory / "spectrum.npz",
            dict(
                **{"mesh_0_" + key: value for key, value in mesh.items()},
                mode_q_fractional=points,
                mode_frequencies_thz=freq[indices],
                mode_eigenvectors=eigs,
                gamma_translation_branches=rigid,
                graph_to_primitive_site=order,
                primitive_lattice_rows_angstrom=p.cell,
                primitive_fractional=p.scaled_positions,
                primitive_atomic_numbers=p.numbers,
                primitive_masses_amu=p.masses,
                geometry_sha256=ident,
                reference_protocol=protocol,
            ),
        )
    finally:
        work.unlink(missing_ok=True)
    _json(directory / "parent.json", raw)
