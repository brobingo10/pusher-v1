"""Compare independently converged endpoints across translation periods before phonons."""

import hashlib
import json
from itertools import combinations

import numpy as np
import spglib
from ase import Atoms
from ase.geometry import find_mic

from . import reduction, variable
from .physics import POLICY, atoms, geometry_sha256

# A comparison period is only a coordinate system. It is never a force input.
STEP = POLICY["displacement_angstrom"]
RECIPE = dict(
    reduction=reduction.PROTOCOL,
    max_delta_ev_atom=reduction.RECIPE["max_delta_ev_atom"],
    max_relative_volume=0.001,
    max_strain=0.001,
    period_symprec=STEP / 2,
    max_repeat_error_angstrom=STEP / 4,
    max_repeat_rms_angstrom=STEP / 8,
    max_rms_angstrom=STEP / 5,
    max_site_angstrom=STEP / 2,
    alignment=dict(
        ltol=0.02, stol=0.05, angle_tol=1, scale=False, primitive_cell=False, attempt_supercell=False
    ),
    strategy="complete linkage, signed force atoms plus baselines, fmax, stress, draw",
)
PROTOCOL = hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()


def _period(a, attempt):
    """Find an unidealized common motif, including for non-nested supercells."""
    # A later successful trial can follow an earlier rejected smaller period.
    # Never reintroduce such a translation through the comparison motif.
    if attempt.get("period_sites", len(a)) < len(a) or attempt["reduction_reason"] not in (
        "no_smaller_cell",
        "structure_mismatch",
        "accepted",
    ):
        return a, 0.0, 0.0
    try:
        found = spglib.standardize_cell(
            (a.cell.array, a.get_scaled_positions(), a.numbers),
            to_primitive=True,
            no_idealize=True,
            symprec=RECIPE["period_symprec"],
        )
    except spglib.SpglibError:
        found = None
    if found is not None and 0 < len(found[2]) < len(a):
        motif = Atoms(numbers=found[2], cell=found[0], scaled_positions=found[1], pbc=True)
        check = reduction._reconstruct(a, motif, tolerance=RECIPE["max_repeat_error_angstrom"])
        if check is not None:
            _, mapping, peak, _ = check
            _, distances = find_mic(a.positions - motif.positions[mapping], motif.cell)
            rms = float(np.sqrt(np.mean(distances**2)))
            if rms <= RECIPE["max_repeat_rms_angstrom"]:
                return motif, peak, rms
    return a, 0.0, 0.0


def _describe(a, rec):
    from pymatgen.core import Structure

    g = rec["geometry"]
    n = len(g["species"])
    if not (
        rec["converged"]
        and variable.passed(rec)
        and geometry_sha256(g) == rec["geometry_sha256"] == a["geometry_sha256"]
        and n == a["verification_sites"]
        and np.isfinite(rec["energy_ev"])
    ):
        raise ValueError("Invalid verified endpoint for grouping")
    crystal = atoms(g)
    motif, error, rms = _period(crystal, a)
    structure = Structure(motif.cell.array, motif.numbers, motif.get_scaled_positions())
    return structure, dict(
        comparison_sites=len(motif),
        repeat_error_angstrom=error,
        repeat_rms_angstrom=rms,
        energy_ev_atom=rec["energy_ev"] / n,
        volume_a3_atom=crystal.get_volume() / n,
        phonon_atoms=variable.phonon_work(a, POLICY["force_cells"])[1],
    )


def _compare(matcher, left, right):
    u, a = left
    v, b = right
    de = abs(a["energy_ev_atom"] - b["energy_ev_atom"])
    va, vb = a["volume_a3_atom"], b["volume_a3_atom"]
    dv = abs(va - vb) / min(va, vb)
    metrics = dict(delta_ev_atom=de, relative_volume=dv)
    if de > RECIPE["max_delta_ev_atom"]:
        return "energy", metrics
    if dv > RECIPE["max_relative_volume"]:
        return "volume", metrics
    if len(u) != len(v) or u.composition != v.composition:
        return "period", metrics

    # Both original cells must have reconstructed this same period. Align only
    # their bases and origins, never allow a further implicit primitive search.
    aligned = matcher.get_s2_like_s1(u, v)
    if aligned is None or aligned.species != u.species:
        return "mapping", metrics
    x, y = u.lattice.matrix, aligned.lattice.matrix
    stretches = np.linalg.svd(np.linalg.solve(x, y), compute_uv=False)
    strain = float(max(stretches.max(), 1 / stretches.min()) - 1)
    delta = aligned.frac_coords - u.frac_coords
    delta -= np.rint(delta)
    distances = np.maximum(np.linalg.norm(delta @ x, axis=1), np.linalg.norm(delta @ y, axis=1))
    # Bound the error of *every* reconstructed image, including both motif residuals.
    peak = float(distances.max()) + a["repeat_error_angstrom"] + b["repeat_error_angstrom"]
    rms = float(np.sqrt(np.mean(distances**2)))
    metrics.update(strain=strain, rms_angstrom=rms, site_bound_angstrom=peak)
    if strain > RECIPE["max_strain"]:
        return "strain", metrics
    if peak > RECIPE["max_site_angstrom"] or rms > RECIPE["max_rms_angstrom"]:
        return "displacement", metrics
    return "equivalent", metrics


def group(attempts, records):
    """Greedy complete-link groups, ordered by the actual nominal phonon work."""
    from pymatgen.core.structure_matcher import ElementComparator, StructureMatcher

    matcher = StructureMatcher(**RECIPE["alignment"], comparator=ElementComparator())
    candidates = {a["draw"]: a for a in attempts if a["status"] == "candidate"}
    info = {i: _describe(a, records[i]) for i, a in candidates.items()}
    comparisons = []
    compatible = set()
    for i, j in combinations(sorted(info), 2):
        reason, metrics = _compare(matcher, info[i], info[j])
        comparisons.append(dict(draws=[i, j], reason=reason, **metrics))
        if reason == "equivalent":
            compatible.add((i, j))
            compatible.add((j, i))

    def rank(i):
        return info[i][1]["phonon_atoms"], candidates[i]["fmax"], candidates[i]["stress_gpa"], i

    groups = []
    for i in sorted(info, key=rank):
        for g in groups:
            if all((i, j) in compatible for j in g["members"]):
                g["members"].append(i)
                break
        else:
            groups.append(dict(rep=i, members=[i], geometry_sha256=candidates[i]["geometry_sha256"]))
    return groups, dict(candidates=[dict(draw=i, **info[i][1]) for i in sorted(info)], pairs=comparisons)
