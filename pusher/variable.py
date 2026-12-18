"""Zero-pressure daughter relaxation and CPU replay of variable-cell ASE updates.

Parent preparation and phonons retain the v1.0 protocol. The recipe and evidence
format for this stage match the variable-cell dataset (release d555a692e64e14af).
"""

import hashlib
import json
from contextlib import contextmanager

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from ase.units import GPa

from .artifacts import bind, load, save, sha
from .physics import POLICY, PROTOCOL, atoms, fd, geometry, geometry_sha256, properties, symmetry

RECIPE = dict(
    base_physics=PROTOCOL,
    fixed_cell=False,
    external_pressure_gpa=0.0,
    max_stress_gpa=0.01,
    fmax_ev_a=POLICY["relax_fmax_ev_a"],
    steps=POLICY["steps"],
    filter="ASE FrechetCellFilter, N, no masks",
    optimizer="ASE BFGS defaults",
    termination="maximum site norm and spectral norm of stress, rebuild",
)
CELL_ID = hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()


def cell_identity(cell):
    if cell == "fixed":
        return {}
    if cell != "variable":
        raise ValueError("Unknown daughter cell policy")
    return dict(cell=cell, cell_protocol=CELL_ID)


@contextmanager
def _norm_stream():
    """Isolate SciPy's stochastic norm estimator for this serial optimization."""
    saved = np.random.get_state()
    try:
        np.random.seed(0)
        yield
    finally:
        np.random.set_state(saved)


def stress_norm(stress):
    s = np.asarray(stress, dtype=float)
    if s.shape != (3, 3) or not np.isfinite(s).all():
        raise ValueError("Invalid stress tensor")
    return float(np.max(np.abs(np.linalg.eigvalsh((s + s.T) * 0.5)))) / GPa


def passed(obs):
    return bool(
        obs["fmax_ev_a"] <= RECIPE["fmax_ev_a"]
        and stress_norm(obs["stress_tensile_ev_a3"]) <= RECIPE["max_stress_gpa"]
    )


def _optimizer(a):
    cell = FrechetCellFilter(a, exp_cell_factor=float(len(a)), scalar_pressure=0.0)
    return BFGS(cell, logfile=None)


def relax(g, calc, folder):
    bind(folder / "start.json", dict(geometry=g, sha=geometry_sha256(g), protocol=CELL_ID))
    file = folder / "relaxed.json"
    if file.exists():
        return load(file)
    a = atoms(g, calc)
    opt = _optimizer(a)
    tr = dict(positions=[], lattice_rows=[], energy_ev=[], forces_ev_a=[], stress_tensile_ev_a3=[])
    with _norm_stream():
        for step in range(RECIPE["steps"] + 1):
            obs = properties(a)
            tr["positions"].append(a.positions.copy())
            tr["lattice_rows"].append(a.cell.array.copy())
            for name in ("energy_ev", "forces_ev_a", "stress_tensile_ev_a3"):
                tr[name].append(obs[name])
            if passed(obs) or step == RECIPE["steps"]:
                break
            opt.step()
            opt.nsteps += 1
    return finish(a, obs, step, tr, calc, folder)


def finish(a, obs, step, tr, calc, folder):
    """Independently rebuild the wrapped endpoint and check both force and stress."""
    final = geometry(a)
    calc.reset()
    b = atoms(final, calc)
    rebuilt = properties(b)
    fd._save_npz(folder / "trajectory.npz", tr)
    rec = dict(
        geometry=final,
        geometry_sha256=geometry_sha256(final),
        steps=step,
        protocol=CELL_ID,
        trajectory_sha256=sha(folder / "trajectory.npz"),
        masses_amu=b.get_masses().tolist(),
        converged=passed(rebuilt) and passed(obs),
        symmetry=symmetry(b),
        stress_gpa=stress_norm(rebuilt["stress_tensile_ev_a3"]),
        **rebuilt,
    )
    save(folder / "relaxed.json", rec)
    return rec


def check_trajectory(start, result, path):
    """Replay all position and log-cell updates without a calculator or GPU."""
    steps, n = result["steps"], len(start["species"])
    if (
        result["protocol"] != CELL_ID
        or result["trajectory_sha256"] != sha(path)
        or type(steps) is not int
        or not 0 <= steps <= RECIPE["steps"]
    ):
        raise ValueError(f"Incompatible variable-cell record at {path}")
    tr = fd._load_npz(path)
    shapes = dict(
        positions=(n, 3), lattice_rows=(3, 3), energy_ev=(), forces_ev_a=(n, 3), stress_tensile_ev_a3=(3, 3)
    )
    if tr.keys() != shapes.keys() or any(
        tr[key].shape != (steps + 1, *shape) or not np.isfinite(tr[key]).all()
        for key, shape in shapes.items()
    ):
        raise ValueError(f"Malformed variable-cell trajectory at {path}")
    a = atoms(start)
    opt = _optimizer(a)
    with _norm_stream():
        for j in range(steps + 1):
            pos, cell = tr["positions"][j], tr["lattice_rows"][j]
            err = max(np.abs(a.positions - pos).max(), np.abs(a.cell.array - cell).max())
            if not err <= 1e-8:
                raise ValueError(f"Variable-cell update disagreement {err} at {path}, step {j}")
            a.set_cell(cell)
            a.set_positions(pos)
            a.calc = SinglePointCalculator(
                a,
                energy=tr["energy_ev"][j],
                forces=tr["forces_ev_a"][j],
                stress=tr["stress_tensile_ev_a3"][j],
            )
            obs = properties(a)
            if (passed(obs) or j == RECIPE["steps"]) != (j == steps):
                raise ValueError(f"Unexpected stopping point at {path}, step {j}")
            if j < steps:
                opt.step()
                opt.nsteps += 1
    f = np.asarray(result["forces_ev_a"])
    if (
        geometry_sha256(geometry(a)) != result["geometry_sha256"]
        or geometry_sha256(result["geometry"]) != result["geometry_sha256"]
        or f.shape != (n, 3)
        or not np.isfinite(f).all()
        or not np.isfinite(result["energy_ev"])
        or np.linalg.norm(f, axis=1).max() != result["fmax_ev_a"]
        or result["stress_gpa"] != stress_norm(result["stress_tensile_ev_a3"])
        or result["masses_amu"] != a.get_masses().tolist()
        or result["converged"] != (passed(result) and passed(obs))
    ):
        raise ValueError(f"Rebuilt endpoint or convergence disagrees at {path}")
    return float(tr["energy_ev"][0])


def phonon_work(attempt, force_cells):
    """Nominal calls and evaluated atoms for baselines and all signed displacements."""
    n = attempt.get("verification_sites", attempt["sites"])
    calls = len(force_cells) * (1 + 6 * n)
    sites = sum(n + 6 * n * attempt["sites"] * k**3 for k in force_cells)
    return calls, sites


def nominal_work(attempts, groups):
    """Standalone work for successful backend calls. Excludes parent screening and retries."""
    # Parent reference, initial geometry, one evaluation per update, and a final wrapped rebuild.
    calls = sum(a["steps"] + 3 for a in attempts)
    sites = sum((a["steps"] + 3) * a["sites"] for a in attempts)
    for a in attempts:
        trials = a.get("reduction_evaluations", [])
        calls += len(trials)
        sites += sum(trials)
    for group in groups:
        extra_calls, extra_sites = phonon_work(attempts[group["rep"]], group["force_cells"])
        calls += extra_calls
        sites += extra_sites
    return dict(nominal_calls=calls, nominal_atom_evaluations=sites)
