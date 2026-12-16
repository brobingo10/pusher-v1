"""Group lower, nonparent endpoints and verify one representative per group."""

import numpy as np
from tqdm import tqdm

from pusher_model.release_geometry import _Geometries

from . import disjoint, variable
from .artifacts import bind, sha
from .artifacts import load as read
from .physics import POLICY, PROTOCOL, atoms, qualify, relax
from .replay import check_trajectory, replay

PARENT_MATCH = dict(
    ltol=1e-5, stol=0.002, angle_tol=0.001, scale=False, primitive_cell=False, attempt_supercell=False
)


def parent_equivalent(expanded, child):
    # Compare identical generation cells with no primitive reduction. A relaxed
    # soft distortion can be smaller than the grouping tolerance for two minima.
    from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
    from pymatgen.core import Structure

    def structure(g):
        return Structure(
            np.asarray(g["lattice_columns_angstrom"]).T, g["species"], g["fractional_coordinates"]
        )

    sm = StructureMatcher(comparator=ElementComparator(), **PARENT_MATCH)
    a, b = structure(expanded), structure(child)
    return sm.fit(a, b) or sm.fit(b, a)


def relax_one(loc, draw, i, calc, matches, *, cell="fixed"):
    parent, g = draw["parent"], draw["geometry"]
    if any(parent[k] != g[k] for k in ("lattice_columns_angstrom", "species")):
        raise ValueError(f"Cell or site order changed at {loc}")
    # Store the reference in the same expanded cell for reproducible resumes.
    reference = loc / "reference.json"
    if not reference.exists():
        bind(reference, dict(parent=parent, energy_ev=float(atoms(parent, calc).get_potential_energy())))
    ref = read(reference)
    if ref["parent"] != parent:
        raise ValueError(f"Changed parent in {loc}")
    run_relax, check = (
        (variable.relax, variable.check_trajectory) if cell == "variable" else (relax, check_trajectory)
    )
    result = run_relax(g, calc, loc)
    key = matches.add(result["geometry"], result["geometry_sha256"])
    scale = 1000 / len(g["species"])
    delta = (result["energy_ev"] - ref["energy_ev"]) * scale
    raw = (check(g, result, loc / "trajectory.npz") - ref["energy_ev"]) * scale
    if not result["converged"]:
        status = "nonconverged"
    elif parent_equivalent(parent, result["geometry"]):
        status = "parent_equivalent"
    elif delta >= 0:
        status = "not_lower"
    else:
        status = "candidate"
    return dict(
        draw=i,
        geometry_sha256=key,
        relaxed_sha256=sha(loc / "relaxed.json"),
        sites=len(g["species"]),
        raw_mev_atom=raw,
        relaxed_mev_atom=delta,
        fmax=result["fmax_ev_a"],
        steps=result["steps"],
        status=status,
        **({"stress_gpa": result["stress_gpa"]} if cell == "variable" else {}),
    )


def group_candidates(attempts, matches):
    """Select the least-force member of each distinct basin before measuring any phonons."""
    groups = []
    for a in sorted(attempts, key=lambda t: t["fmax"]):
        if a["status"] != "candidate":
            continue
        key = a["geometry_sha256"]
        group = next((g for g in groups if matches.same(key, g["geometry_sha256"])), None)
        if group is None:
            group = dict(rep=a["draw"], geometry_sha256=key, members=[])
            groups.append(group)
        group["members"].append(a["draw"])
    return groups


def measure(folder, draws, calc, *, checking=False, cell="fixed", lowk=False):
    identity = variable.cell_identity(cell)
    if lowk and cell != "variable":
        raise ValueError("LowK requires simultaneous zero-pressure relaxation")
    if lowk and calc is not None and not checking:
        disjoint.relax(folder, draws, calc)
    matches = _Geometries()
    attempts = []
    for i, draw in enumerate(tqdm(draws, desc=f"{cell.capitalize()}-cell relaxation", unit="draw")):
        loc = folder / str(i)
        if checking:
            for name in ("start.json", "relaxed.json", "reference.json", "trajectory.npz"):
                if not (loc / name).is_file():
                    raise ValueError(f"Missing relaxation evidence at {loc / name}")
        attempt = relax_one(loc, draw, i, calc, matches, cell=cell)
        attempts.append(attempt)
        print(
            folder, i, attempt["status"], attempt["steps"], round(attempt["relaxed_mev_atom"], 4), flush=True
        )

    groups = group_candidates(attempts, matches)
    for group in groups:
        loc = folder / str(group["rep"])
        path = loc / "verification.json"
        if not checking and not path.exists():
            record = read(loc / "relaxed.json")
            if lowk:
                disjoint.forces(loc, record, calc)
            bind(path, qualify(record, None if lowk else calc, loc, "target"))
        evidence = read(path)
        group.update(verification_sha256=sha(path), decision=evidence["decision"], reason=evidence["reason"])
        if cell == "variable":
            completed = evidence["cells"] or evidence.get("completed_cells", [])
            group["force_cells"] = [c["force_cell"] for c in completed]
            if evidence["reason"] == "gamma_translations":
                group["force_cells"].append(evidence["diagnostic"]["force_cell"])
        check = replay(loc, quarantine=lowk)
        if checking:
            original = read(loc / "replay.json")
            # Last-bit differences in independent CPU eigensolves are allowed.
            if check is not None and original is not None and "max_delta_thz" in check:
                if not 0 <= original["max_delta_thz"] < 2e-5:
                    raise ValueError("Invalid recorded phonon replay error")
                check["max_delta_thz"] = original["max_delta_thz"]
            if check != original:
                raise ValueError(f"Changed phonon decision at {loc}")
        else:
            bind(loc / "replay.json", check)
        cells = evidence["cells"]
        if check and check.get("reason") == "ambiguous_direct_gamma":
            group.update(decision=check["decision"], reason=check["reason"])
        for i in group["members"]:
            attempts[i]["status"] = group["decision"]
        print(folder, group["rep"], group["decision"], group["reason"], flush=True)
        if lowk:
            group["force_cells"] = POLICY["force_cells"]
        minima = [level["minimum_frequency_thz"] for cell in cells for level in (cell["half_mesh"], cell)]
        group.update(
            minima_thz=minima,
            strict=group["decision"] == "qualified" and len(minima) == 4 and min(minima) >= 0,
            replay=check,
        )
    summary = dict(protocol=PROTOCOL, attempts=attempts, groups=groups, **identity)
    if checking:
        if read(folder / "summary.json") != summary:
            raise ValueError("Physical summary disagrees with replay")
    else:
        bind(folder / "summary.json", summary)
    return summary
