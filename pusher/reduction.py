"""Validate translational periods without idealizing a relaxed lattice or its sites."""

import hashlib
import json

import numpy as np
import spglib
from ase import Atoms
from ase.build import make_supercell
from ase.geometry import get_distances

from . import variable
from .artifacts import bind, load, sha
from .physics import atoms, geometry, geometry_sha256, properties, symmetry
from .structures import parent_equivalent

RECIPE = dict(
    relaxation=variable.CELL_ID,
    symprec_angstrom=[1e-5, 1e-4, 1e-3],
    max_distance_angstrom=5e-4,
    max_delta_ev_atom=1e-5,
    max_delta_force_ev_a=variable.RECIPE["fmax_ev_a"],
    max_delta_stress_gpa=0.005,
    strategy="unidealized primitive, smallest first, original force lattices and unfolded grids",
)
PROTOCOL = hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()


def _proposals(a):
    """Try distinct periods from tight to loose searches, smallest cell first."""
    cell = (a.cell.array, a.get_scaled_positions(), a.numbers)
    proposals = {}
    for tol in RECIPE["symprec_angstrom"]:
        try:
            result = spglib.standardize_cell(cell, to_primitive=True, no_idealize=True, symprec=tol)
        except spglib.SpglibError:
            continue
        if result is None:
            continue
        lattice, frac, numbers = result
        n = len(numbers)
        if not 0 < n < len(a) or n in proposals:
            continue
        if not (np.isfinite(lattice).all() and np.linalg.det(lattice) > 0 and np.isfinite(frac).all()):
            continue
        proposals[n] = tol, Atoms(numbers=numbers, cell=lattice, scaled_positions=frac, pbc=True)
    return [proposals[n] for n in sorted(proposals)]


def _reconstruct(a, primitive, *, tolerance=RECIPE["max_distance_angstrom"]):
    """Require a bijection with a genuine integer supercell in the same Cartesian frame."""
    if len(a) % len(primitive) or primitive.cell.rank != 3:
        return None
    matrix = np.rint(np.linalg.solve(primitive.cell.array.T, a.cell.array.T)).astype(int)
    if round(np.linalg.det(matrix)) != len(a) // len(primitive) or not np.allclose(
        primitive.cell.array.T @ matrix, a.cell.array.T, atol=1e-8, rtol=0
    ):
        return None
    expanded = make_supercell(primitive, matrix.T, order="cell-major")
    _, distances = get_distances(a.positions, expanded.positions, cell=a.cell, pbc=True)
    match = (a.numbers[:, None] == expanded.numbers) & (distances <= tolerance)
    if not (np.all(match.sum(axis=0) == 1) and np.all(match.sum(axis=1) == 1)):
        return None
    mapping = match.argmax(axis=1) % len(primitive)
    return matrix, mapping, float(distances[match].max()), expanded


def _observe(g, calc, saved, index):
    if saved is not None:
        try:
            return saved["trials"][index]["observation"]
        except (IndexError, KeyError) as exc:
            raise ValueError("Missing primitive observation in reduction evidence") from exc
    if calc is None:
        raise ValueError("Missing calculator for a new primitive evaluation")
    calc.reset()
    try:
        return properties(atoms(g, calc))
    except FloatingPointError:
        # Nonfinite observations cannot establish equivalence. Backend failures
        # (including CUDA OOM) must interrupt the run before reduction is bound.
        return None


def _assess(original, ref, obs, mapping, n):
    """Compare all components in the unrotated frame, including every repeated force."""
    if obs is None:
        return "invalid_observation", {}
    f = np.asarray(obs["forces_ev_a"])
    if (
        f.shape != (n, 3)
        or not np.isfinite(f).all()
        or not np.isfinite(obs["energy_ev"])
        or np.linalg.norm(f, axis=1).max() != obs["fmax_ev_a"]
    ):
        raise ValueError("Invalid primitive observation")
    energy = obs["energy_ev"] / n
    df = f[mapping] - original["forces_ev_a"]
    ds = np.asarray(obs["stress_tensile_ev_a3"]) - original["stress_tensile_ev_a3"]
    errors = dict(
        delta_ev_atom=abs(energy - original["energy_ev"] / len(mapping)),
        delta_force_ev_a=float(np.linalg.norm(df, axis=1).max()),
        delta_stress_gpa=variable.stress_norm(ds),
    )
    if not variable.passed(obs):
        return "nonconverged", errors
    for key, value in errors.items():
        if value > RECIPE["max_" + key]:
            return key, errors
    if energy >= ref["energy_ev"] / len(mapping):
        return "not_lower", errors
    return "accepted", errors


def select(folder, original, ref, calc, *, checking=False, resume_calc=None):
    """Bind trial observations separately from BFGS. CPU replay repeats every acceptance test."""
    path = folder / "reduction.json"
    saved = load(path) if checking or path.exists() else None
    a = atoms(original["geometry"])
    trials = []
    evidence = dict(protocol=PROTOCOL, relaxed_sha256=sha(folder / "relaxed.json"), trials=trials)
    selected = original
    evaluated = []
    for tol, primitive in _proposals(a):
        g = geometry(primitive)
        n = len(primitive)
        trial = dict(sites=n, symprec_angstrom=tol, geometry_sha256=geometry_sha256(g))
        trials.append(trial)
        reconstruction = _reconstruct(a, atoms(g))
        if reconstruction is None:
            trial.update(reason="structure_mismatch")
            continue
        matrix, mapping, distance, expanded = reconstruction
        trial.update(
            expansion_matrix=matrix.tolist(), site_map=mapping.tolist(), max_distance_angstrom=distance
        )
        if parent_equivalent(ref["parent"], geometry(expanded)):
            trial.update(reason="parent_equivalent")
            continue
        evaluated.append(n)
        if saved is None and resume_calc:
            calc = resume_calc(n, 1)
        obs = _observe(g, calc, saved, len(trials) - 1)
        reason, errors = _assess(original, ref, obs, mapping, n)
        trial.update(reason=reason, observation=obs, **errors)
        if reason == "accepted":
            selected = dict(
                geometry=g,
                geometry_sha256=trial["geometry_sha256"],
                masses_amu=primitive.get_masses().tolist(),
                expansion_matrix=matrix.tolist(),
                relaxed_sha256=evidence["relaxed_sha256"],
                protocol=PROTOCOL,
                converged=True,
                symmetry=symmetry(primitive),
                stress_gpa=variable.stress_norm(obs["stress_tensile_ev_a3"]),
                **obs,
            )
            evidence["primitive"] = selected
            break
    bind(path, evidence)
    return selected, dict(
        reduction_sha256=sha(path),
        reduction_reason=trials[-1]["reason"] if trials else "no_smaller_cell",
        verification_sites=len(selected["geometry"]["species"]),
        period_sites=next((t["sites"] for t in trials if "site_map" in t), len(a)),
        reduction_evaluations=evaluated,
    )


def verification_record(folder):
    """The trajectory always ends at relaxed.json, even if a smaller cell was verified."""
    path = folder / "reduction.json"
    if path.exists():
        evidence = load(path)
        if evidence["protocol"] != PROTOCOL or evidence["relaxed_sha256"] != sha(folder / "relaxed.json"):
            raise ValueError(f"Incompatible reduction evidence at {path}")
        if "primitive" in evidence:
            return evidence["primitive"]
    return load(folder / "relaxed.json")
