"""Replay the signed forces with independent direct Phonopy solves."""

import numpy as np
from ase.optimize import BFGS

from . import mesh as ranges
from .artifacts import load, sha
from .physics import POLICY, atoms, fd, force_identity, force_matrix, gamma_diagnostic, geometry_sha256
from .progress import task
from .reduction import verification_record


def direct_mesh(ph, c, diagnostics=None, expansion=None):
    """Full direct solves, with the 16³ mesh embedded as even addresses of the 32³ grid."""
    n = c["grid"][0]
    points, half = ranges.grid_points(n, expansion)
    gamma = ph.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=True)
    m = np.sqrt(ph.primitive.masses / ph.primitive.masses.sum())
    basis = (m[:, None, None] * np.eye(3)).reshape(-1, 3)
    weights = np.sum(abs(basis.T @ gamma.eigenvectors[0]) ** 2, axis=0)
    rigid = np.argsort(weights)[-3:]
    if diagnostics is not None:
        diagnostics.append(
            dict(
                force_cell=c["force_cell"],
                frequencies_thz=gamma.frequencies[0].tolist(),
                translation_weights=weights.tolist(),
                third_largest_weight=float(min(weights[rigid])),
            )
        )
    if not (np.min(weights[rigid]) > 0.99):
        if diagnostics is not None:
            return []
        raise ValueError("Could not identify three rigid translations in direct replay")
    all_freq = np.empty((len(points), len(m) * 3))
    all_freq[0] = gamma.frequencies[0]
    all_freq[0, rigid] = np.inf
    with task("Independent replay · q points", len(points), initial=1, detail=True) as advance:
        chunk = fd.qpoint_chunk(3 * len(m), 512)
        for start in range(1, len(points), chunk):
            sub = slice(start, start + chunk)
            all_freq[sub] = ph.run_qpoints(points[sub]).frequencies
            advance(len(points[sub]))
    errors = []
    for receipt, arr in [(c, all_freq), (c["half_mesh"], all_freq[half])]:
        below = arr < POLICY["frequency_floor_thz"]
        if not (len(arr) == receipt["q_points"]):
            raise ValueError("Grid size mismatch")
        if not (int(below.any(axis=1).sum()) == receipt["below_floor_q_points"]):
            raise ValueError("Unstable point count changed")
        if not (int(below.sum()) == receipt["below_floor_modes"]):
            raise ValueError("Unstable mode count changed")
        errors.append(abs(float(arr.min()) - receipt["minimum_frequency_thz"]))
    return errors


def check_replay(directory, check):
    """Match the stored decision while allowing last-bit differences in CPU eigensolves."""
    original = load(directory / "replay.json")
    if check is not None and original is not None and "max_delta_thz" in check:
        if not 0 <= original["max_delta_thz"] < 2e-5:
            raise ValueError("Invalid recorded phonon replay error")
        check = dict(check, max_delta_thz=original["max_delta_thz"])
    if check != original:
        raise ValueError(f"Changed phonon decision at {directory}")
    return original


def _check_empty(directory, rec, receipt, skipped, adaptive):
    """An empty spectrum requires either a failed relaxation or a reproducible Γ ambiguity."""
    if receipt["reason"] != "gamma_translations":
        if skipped or receipt["decision"] != "nonconverged" or rec["converged"]:
            raise ValueError("Invalid nonconvergence receipt")
        return
    diag = receipt["diagnostic"]
    if receipt["decision"] != "inconclusive":
        raise ValueError("Unexpected decision for ambiguous translations")
    sizes = [c["force_cell"] for c in receipt["completed_cells"]] + [diag["force_cell"]]
    if sizes not in ([3], [3, 4]) or skipped != (adaptive and sizes == [3]):
        raise ValueError("Invalid force cells for ambiguous translations")
    again = gamma_diagnostic(rec, directory, diag["force_cell"])
    for key in ["ifc_sha256", "baseline_sha256"]:
        if not (again[key] == diag[key]):
            raise ValueError("Gamma evidence digest mismatch")
    np.testing.assert_allclose(again["gamma_thz"], diag["gamma_thz"], atol=1e-9)
    for c in receipt["completed_cells"]:
        if not (sha(directory / f"fc{c['force_cell']}" / "raw.npz") == c["ifc_sha256"]):
            raise ValueError("IFCs changed for a completed cell")


def _load_force_cell(directory, rec, c):
    """Reconstruct conditioned IFCs from the signed forces and check the baseline."""
    g = rec["geometry"]
    n = len(g["species"])
    if [m["grid"] for m in (c["half_mesh"], c)] != [[k] * 3 for k in POLICY["meshes"]]:
        raise ValueError("Unexpected phonon grid")
    size = c["force_cell"]
    d = directory / f"fc{size}"
    if not (sha(d / "baseline.npz") == c["baseline_sha256"]):
        raise ValueError("Baseline digest mismatch")
    if not (sha(d / "raw.npz") == c["ifc_sha256"]):
        raise ValueError("Signed force digest mismatch")
    if load(d / "identity.json") != force_identity(rec, size):
        raise ValueError("Force cell identity mismatch")
    matrix = force_matrix(rec, size)
    ph = fd._phonon(g, atoms(g).get_masses(), matrix, POLICY)
    if c["supercell_sites"] != len(ph.supercell) or (
        "expansion_matrix" in rec and c["supercell_matrix"] != matrix.tolist()
    ):
        raise ValueError("Wrong force supercell")
    with np.load(d / "raw.npz", allow_pickle=False) as ar:
        signed = ar["signed_forces_ev_a"]
        if not np.array_equal(ar["ifc_supercell_matrix"], matrix):
            raise ValueError("Wrong stored force matrix")
        if not (signed.shape == (n, 3, 2, len(ph.supercell), 3)):
            raise ValueError("Wrong signed force dimensions")
        if not (np.isfinite(signed).all()):
            raise ValueError("Nonfinite signed forces")
        fc = (signed[:, :, 0] - signed[:, :, 1]) / (2 * POLICY["displacement_angstrom"])
        ph.force_constants = np.ascontiguousarray(fc.transpose(0, 2, 1, 3))
        ph.symmetrize_force_constants(level=2, show_drift=False)
        np.testing.assert_allclose(
            ph.force_constants, ar["compact_fc_conditioned_ev_a2"], rtol=0, atol=1.0e-10
        )
    with np.load(d / "baseline.npz", allow_pickle=False) as ar:
        np.testing.assert_array_equal(ar["fractional_coordinates"], g["fractional_coordinates"])
        np.testing.assert_array_equal(ar["lattice_columns_angstrom"], g["lattice_columns_angstrom"])
        if not (np.isfinite(ar["forces_ev_a"]).all()):
            raise ValueError("Nonfinite baseline forces")
        if not (float(np.linalg.norm(ar["forces_ev_a"], axis=1).max()) == c["max_force_ev_a"]):
            raise ValueError("Baseline maximum force changed")
    return ph


def _minimum_error(ph, level):
    q = level["minimum_q_fractional"]
    solution = ph.run_qpoints([q], with_eigenvectors=True)
    freq = solution.frequencies[0]
    if np.max(np.abs(q)) < 1.0e-10:
        m = np.sqrt(ph.primitive.masses / ph.primitive.masses.sum())
        T = (m[:, None, None] * np.eye(3)).reshape(3 * len(m), 3)
        overlap = np.sum(abs(T.T @ solution.eigenvectors[0]) ** 2, axis=0)
        freq = np.delete(freq, np.argsort(overlap)[-3:])
    return abs(float(np.min(freq)) - level["minimum_frequency_thz"])


def replay(directory, *, parent=False, quarantine=False, adaptive=None):
    """Check the evaluation's bound policy or infer it from a standalone receipt."""
    rec = load(directory / "relaxed.json") if parent else verification_record(directory)
    g = rec["geometry"]
    tag = geometry_sha256(g)
    receipt = load(directory / ("screen.json" if parent else "verification.json"))
    full = receipt["decision"] == "qualified"
    skipped = "skipped_force_cells" in receipt
    if adaptive is None:
        adaptive = skipped
    if skipped and (parent or not adaptive or full or receipt["skipped_force_cells"] != [4]):
        raise ValueError("Invalid 4³ skip in phonon receipt")
    if tag != rec["geometry_sha256"]:
        raise ValueError(f"Geometry digest mismatch at {directory}")
    if not receipt["cells"]:
        _check_empty(directory, rec, receipt, skipped, adaptive)
        return None
    expected = [3] if skipped else POLICY["force_cells"]
    if [c["force_cell"] for c in receipt["cells"]] != expected:
        raise ValueError("Unexpected force cells in phonon receipt")
    role = "parent" if parent else "target"
    decision, reason = ranges.decide(receipt["cells"], role, POLICY, allow_veto=skipped)
    if decision == "pending" or (decision, reason) != (receipt["decision"], receipt["reason"]):
        raise ValueError("Replayed decision differs from the recorded outcome")
    errors = []
    diagnostics = [] if quarantine and full and not parent else None
    for c in receipt["cells"]:
        ph = _load_force_cell(directory, rec, c)
        if full:
            errors.extend(direct_mesh(ph, c, diagnostics, rec.get("expansion_matrix")))
        errors.extend(_minimum_error(ph, level) for level in (c, c["half_mesh"]))
    if diagnostics and any(c["third_largest_weight"] <= 0.99 for c in diagnostics):
        return dict(
            decision="inconclusive",
            reason="ambiguous_direct_gamma",
            raw_decision=receipt["decision"],
            role="target",
            full_grid=False,
            cells=diagnostics,
        )
    if not (max(errors) < 2e-5):
        raise ValueError("Phonon minima disagree by at least 0.00002 THz")
    return dict(
        max_delta_thz=max(errors),
        decision=decision,
        role=role,
        full_grid=full,
    )


def check_trajectory(start, result, path):
    """Validate cached state and reconstruct ASE BFGS updates from every saved force."""
    n = len(start["species"])
    steps = result["steps"]
    g = result["geometry"]
    if any(g[k] != start[k] for k in ("species", "lattice_columns_angstrom")):
        raise ValueError("Relaxation changed the cell or species")
    force = np.asarray(result["forces_ev_a"])
    if (
        force.shape != (n, 3)
        or np.linalg.norm(force, axis=1).max() != result["fmax_ev_a"]
        or result["converged"] != (result["fmax_ev_a"] <= POLICY["relax_fmax_ev_a"])
    ):
        raise ValueError("Rebuilt forces and convergence flag disagree")
    with np.load(path, allow_pickle=False) as tr:
        positions, forces, energies = tr["positions_angstrom"], tr["forces_ev_a"], tr["energy_ev"]
    if (
        positions.shape != forces.shape
        or positions.shape != (steps + 1, n, 3)
        or energies.shape != (steps + 1,)
        or steps > POLICY["steps"]
        or not all(np.isfinite(a).all() for a in (positions, forces, energies))
    ):
        raise ValueError(f"Malformed BFGS trajectory at {path}")
    original = atoms(start)
    final = atoms(g)
    np.testing.assert_allclose(positions[0], original.positions, atol=1e-10, rtol=0)
    wraps = np.linalg.solve(final.cell.array.T, (positions[-1] - final.positions).T)
    np.testing.assert_allclose(wraps, np.rint(wraps), atol=1e-10, rtol=0)
    norms = np.linalg.norm(forces, axis=2).max(axis=1)
    tol = POLICY["relax_fmax_ev_a"]
    if np.any(norms[:-1] < tol) or (steps < POLICY["steps"] and norms[-1] >= tol):
        raise ValueError(f"Unexpected BFGS stopping point at {path}")
    opt = BFGS(original, logfile=None)
    for pos, f, expected in zip(positions[:-1], forces[:-1], positions[1:], strict=True):
        delta, lengths = opt.prepare_step(pos.ravel(), -f.ravel())
        actual = pos.ravel() + opt.determine_step(delta, lengths)
        if not np.max(np.abs(actual - expected.ravel())) <= 1.0e-8:
            raise ValueError(f"BFGS update differs by more than 1e-8 angstrom at {path}")
    return float(energies[0])
