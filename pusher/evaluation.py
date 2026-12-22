"""Group lower, nonparent endpoints and verify one representative per group."""

from pusher_model.release_geometry import _Geometries

from . import deduplication, disjoint, reduction, variable
from .artifacts import bind, sha
from .artifacts import load as read
from .physics import DAUGHTER_VERIFICATION, POLICY, PROTOCOL, atoms, qualify, relax
from .progress import log, track
from .replay import check_trajectory, replay
from .structures import parent_equivalent


def relax_one(loc, draw, i, calc, matches, *, cell="fixed", reduce_cells=None, checking=False):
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
    steps = result["steps"]
    info = {}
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
        if reduce_cells is None:
            # Allow standalone CPU replay of a pre-reduction relaxation archive.
            reduce_cells = calc is not None or (loc / "reduction.json").exists()
        if cell == "variable" and reduce_cells:
            result, info = reduction.select(loc, result, ref, calc, checking=checking)
            if "expansion_matrix" in result:
                delta = 1000 * (
                    result["energy_ev"] / info["verification_sites"] - ref["energy_ev"] / len(g["species"])
                )
    key = result["geometry_sha256"]
    if matches is not None:
        matches.add(result["geometry"], key)
    return dict(
        draw=i,
        geometry_sha256=key,
        relaxed_sha256=sha(loc / "relaxed.json"),
        sites=len(g["species"]),
        raw_mev_atom=raw,
        relaxed_mev_atom=delta,
        fmax=result["fmax_ev_a"],
        steps=steps,
        status=status,
        **info,
        **({"stress_gpa": result["stress_gpa"]} if cell == "variable" else {}),
    )


def group_candidates(attempts, matches, *, smallest_first=True):
    """Prefer fewer displaced sites, then smaller force cells and lower residual force."""

    def rank(a):
        if not smallest_first:
            return (a["fmax"],)
        return a.get("verification_sites", a["sites"]), a["sites"], a["fmax"], a["draw"]

    groups = []
    for a in sorted((a for a in attempts if a["status"] == "candidate"), key=rank):
        key = a["geometry_sha256"]
        group = next((g for g in groups if matches.same(key, g["geometry_sha256"])), None)
        if group is None:
            group = dict(rep=a["draw"], geometry_sha256=key, members=[])
            groups.append(group)
        group["members"].append(a["draw"])
    return groups


def measure(
    folder,
    draws,
    calc,
    *,
    checking=False,
    cell="fixed",
    lowk=False,
    reduce_cells=True,
    physical_matching=True,
    adaptive=True,
):
    identity = variable.cell_identity(cell)
    if adaptive:
        identity.update(daughter_verification=DAUGHTER_VERIFICATION)
    reduce_cells = cell == "variable" and reduce_cells
    physical_matching = reduce_cells and physical_matching
    if reduce_cells:
        identity.update(reduction_protocol=reduction.PROTOCOL)
    if lowk and cell != "variable":
        raise ValueError("LowK requires simultaneous zero-pressure relaxation")
    if lowk and calc is not None and not checking:
        disjoint.relax(folder, draws, calc)
    # Archived runs retain their grouping and representative policy.
    matches = None if physical_matching else _Geometries(match_supercells=not reduce_cells)
    attempts = []
    label = "Checking relaxation trajectories" if checking or lowk else f"{cell.capitalize()}-cell relaxation"
    for i, draw in enumerate(track(draws, label)):
        loc = folder / str(i)
        if checking:
            for name in ("start.json", "relaxed.json", "reference.json", "trajectory.npz"):
                if not (loc / name).is_file():
                    raise ValueError(f"Missing relaxation evidence at {loc / name}")
        attempt = relax_one(
            loc, draw, i, calc, matches, cell=cell, reduce_cells=reduce_cells, checking=checking
        )
        attempts.append(attempt)

    if physical_matching:
        records = {
            a["draw"]: reduction.verification_record(folder / str(a["draw"]))
            for a in attempts
            if a["status"] == "candidate"
        }
        groups, evidence = deduplication.group(attempts, records)
        identity.update(deduplication_protocol=deduplication.PROTOCOL, deduplication=evidence)
    else:
        groups = group_candidates(attempts, matches, smallest_first=reduce_cells)
    if groups:
        log(f"Distinct candidates · {len(groups)} of {len(draws)}")
    for group in track(groups, "Verifying phonons", detail=True):
        log(f"Phonons · draw {group['rep'] + 1:03d}")
        loc = folder / str(group["rep"])
        path = loc / "verification.json"
        if not checking and not path.exists():
            record = reduction.verification_record(loc)
            collect = disjoint.forces if lowk else None
            bind(path, qualify(record, calc, loc, "target", adaptive=adaptive, collect=collect))
        evidence = read(path)
        group.update(verification_sha256=sha(path), decision=evidence["decision"], reason=evidence["reason"])
        if cell == "variable" or adaptive:
            completed = evidence["cells"] or evidence.get("completed_cells", [])
            group["force_cells"] = [c["force_cell"] for c in completed]
            if evidence["reason"] == "gamma_translations":
                group["force_cells"].append(evidence["diagnostic"]["force_cell"])
        if "skipped_force_cells" in evidence:
            group["skipped_force_cells"] = evidence["skipped_force_cells"]
        check = replay(loc, quarantine=lowk, adaptive=adaptive)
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
        if lowk and not adaptive:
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
