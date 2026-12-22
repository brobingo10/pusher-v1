"""Fixed-cell Pusher calculations on the pinned TACE-OAM-L potential."""

import hashlib
import json
import time

import numpy as np
import spglib
from ase import Atoms
from ase.optimize import BFGS

from pusher_model import FREQUENCY_FLOOR_THZ, TACE_SHA256
from pusher_model.budget import VRAM_FRACTION
from pusher_model.daughter_physics import geometry_sha256

from . import force_constants as fd
from . import mesh as dense
from .artifacts import bind, load, save, sha
from .bounded import bounded
from .progress import task
from .weights import ensure

PROTO = "5f02e11f980bbf17787884ea99cbb42c27fd134b"
POLICY = dict(
    model="TACE-OAM-L",
    checkpoint_sha256=TACE_SHA256,
    prototype=PROTO,
    backend="OpenEquivariance",
    float32=True,
    tf32=False,
    displacement_angstrom=0.01,
    unit_frequency_factor_thz=15.633302,
    force_tolerance_ev_a=0.001,
    frequency_floor_thz=FREQUENCY_FLOOR_THZ,
    convergence_tolerance_thz=0.02,
    force_cells=[3, 4],
    meshes=[16, 32],
    conditioning_grid=8,
    relax_fmax_ev_a=0.0005,
    steps=300,
    symprec=1.0e-7,
    fixed_cell=True,
    nac=False,
)
PROTOCOL = hashlib.sha256(json.dumps(POLICY, sort_keys=True).encode()).hexdigest()
DAUGHTER_VERIFICATION = "adaptive_fc3_v1"


def geometry(atoms):
    return dict(
        species=atoms.get_chemical_symbols(),
        lattice_columns_angstrom=atoms.cell.array.T.tolist(),
        fractional_coordinates=atoms.get_scaled_positions().tolist(),
    )


def calculator(path, device, *, vram_fraction=VRAM_FRACTION, download=False):
    import torch
    from tace.interface.ase import TACEAseCalc

    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("TACE physical verification requires CUDA and OpenEquivariance")
    torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    path = ensure(path, download=download)
    calc = TACEAseCalc(str(path), device="cuda", dtype="float32", enable_oeq=True)
    from openequivariance import TensorProductConv

    if not any(isinstance(m, TensorProductConv) for m in calc.model.modules()):
        raise RuntimeError("Expected fused TACE")
    return bounded(calc, fraction=vram_fraction)


def atoms(g, calc=None):
    return Atoms(
        g["species"],
        cell=np.array(g["lattice_columns_angstrom"]).T,
        scaled_positions=g["fractional_coordinates"],
        pbc=True,
        calculator=calc,
    )


def properties(a):
    forces = a.get_forces().astype(float)
    stress = a.get_stress(voigt=False).astype(float)
    energy = float(a.get_potential_energy())
    if not (np.isfinite(forces).all() and np.isfinite(stress).all() and np.isfinite(energy)):
        raise FloatingPointError("Nonfinite E/F/stress")
    return dict(
        energy_ev=energy,
        forces_ev_a=forces.tolist(),
        stress_tensile_ev_a3=stress.tolist(),
        fmax_ev_a=float(np.linalg.norm(forces, axis=1).max()),
    )


def symmetry(a):
    ds = spglib.get_symmetry_dataset((a.cell.array, a.get_scaled_positions(), a.numbers), symprec=1e-2)
    return dict(number=int(ds.number), symbol=ds.international) if ds else None


def relax(g, calc, out):
    out.mkdir(parents=True, exist_ok=True)
    bind(out / "start.json", dict(geometry=g, protocol=PROTOCOL))
    file = out / "relaxed.json"
    if file.exists():
        record = load(file)
        if geometry_sha256(record["geometry"]) != record["geometry_sha256"]:
            raise ValueError(f"Relaxed geometry digest mismatch at {file}")
        return record
    a = atoms(g, calc)
    opt = BFGS(a, logfile=None)
    positions = []
    energies = []
    forces = []
    with task("Fixed-cell relaxation", detail=True) as advance:
        for _ in opt.irun(fmax=POLICY["relax_fmax_ev_a"], steps=POLICY["steps"]):
            advance(description=f"Fixed-cell relaxation · step {opt.nsteps}")
            positions.append(a.positions.copy())
            energies.append(a.get_potential_energy())
            forces.append(a.get_forces())
            if not np.isfinite(energies[-1]) or not np.isfinite(forces[-1]).all():
                raise ValueError("Divergent relaxation")
    # Re-evaluate after wrapping/rebuilding, exactly as the released coordinates are read.
    final = geometry(a)
    calc.reset()
    b = atoms(final, calc)
    obs = properties(b)
    record = dict(
        geometry=final,
        geometry_sha256=geometry_sha256(final),
        masses_amu=b.get_masses().tolist(),
        steps=opt.nsteps,
        converged=obs["fmax_ev_a"] <= POLICY["relax_fmax_ev_a"],
        symmetry=symmetry(b),
        **obs,
    )
    fd._save_npz(
        out / "trajectory.npz",
        dict(positions_angstrom=positions, energy_ev=energies, forces_ev_a=forces),
    )
    save(file, record)
    return record


def force_matrix(rec, size):
    """Replicate the original relaxed lattice, even for a non-diagonal reduction."""
    return size * np.asarray(rec.get("expansion_matrix", np.eye(3)), dtype=int)


def force_identity(rec, size):
    identity = dict(geometry_sha256=rec["geometry_sha256"], force_cell=size, protocol=PROTOCOL)
    if "expansion_matrix" in rec:
        identity["supercell_matrix"] = force_matrix(rec, size).tolist()
    return identity


def cell(rec, calc, work, size, parent):
    work.mkdir(parents=True, exist_ok=True)
    g = rec["geometry"]
    tag = geometry_sha256(g)
    if tag != rec["geometry_sha256"]:
        raise ValueError("Force cell geometry digest mismatch")
    bind(work / "identity.json", force_identity(rec, size))
    measurement = work / "measurement.json"
    if measurement.exists():
        saved = load(measurement)
        if saved["ifc_sha256"] != sha(work / "raw.npz") or saved["baseline_sha256"] != sha(
            work / "baseline.npz"
        ):
            raise ValueError("IFC digest mismatch")
        return saved
    start = time.monotonic()
    masses = atoms(g).get_masses()
    ph = fd._phonon(g, masses, force_matrix(rec, size), POLICY)
    order = fd._site_order(g, ph)
    meter = fd._Meter(work)
    base = fd._baseline(g, masses, calc, work / "baseline.npz", meter)
    raw = fd._signed_ifcs(ph, calc, work, POLICY["displacement_angstrom"], meter)
    with np.load(raw, allow_pickle=False) as ar:
        images, blocks = dense._periodic_blocks(ph, ar, POLICY)
    factor = POLICY["unit_frequency_factor_thz"]
    _, rigid = dense._gamma(images, blocks, ph.primitive.masses, factor)
    half, fine = POLICY["meshes"]
    full = dense._dense_grid(
        images,
        blocks,
        np.full(3, fine, dtype=int),
        rigid,
        factor,
        POLICY["frequency_floor_thz"],
        expansion=rec.get("expansion_matrix"),
        half_grid=np.full(3, half, dtype=int),
    )
    if parent and size == 3 and full["minimum_frequency_thz"] < POLICY["frequency_floor_thz"]:
        mesh = fd._mesh(ph, np.full(3, POLICY["conditioning_grid"], dtype=int))
        fd._parent_outputs(g, masses, base, ph, order, mesh, rigid, work.parent, tag, PROTOCOL)
    full.update(
        max_force_ev_a=float(np.linalg.norm(base["forces_ev_a"], axis=1).max()),
        force_cell=size,
        supercell_sites=len(ph.supercell),
        ifc_sha256=sha(raw),
        baseline_sha256=sha(work / "baseline.npz"),
        seconds=time.monotonic() - start,
    )
    if "expansion_matrix" in rec:
        full["supercell_matrix"] = ph.supercell_matrix.tolist()
    save(measurement, full)
    return full


GAMMA_AMBIGUOUS = "Inconclusive Γ translation overlaps or acoustic frequencies"


def gamma_diagnostic(rec, out, size):
    """Preserve evidence for a rejected translation test, without inferring a minimum."""
    d = out / f"fc{size}"
    g = rec["geometry"]
    ph = fd._phonon(g, atoms(g).get_masses(), force_matrix(rec, size), POLICY)
    with np.load(d / "raw.npz", allow_pickle=False) as ar:
        images, blocks = dense._periodic_blocks(ph, ar, POLICY)
    w, vec = np.linalg.eigh(dense._direct([[0.0, 0.0, 0.0]], images, blocks)[0])
    freq = dense._frequencies(w, POLICY["unit_frequency_factor_thz"])
    projection = dense._translation_projection(
        dict(masses_amu=ph.primitive.masses, gamma_eigenvectors=vec), len(ph.primitive)
    )
    try:
        dense._gamma_translation_branches(freq, projection)
    except ValueError as e:
        if str(e) != GAMMA_AMBIGUOUS:
            raise
    else:
        raise ValueError("Cannot reproduce Γ ambiguity")
    return dict(
        force_cell=size,
        ifc_sha256=sha(d / "raw.npz"),
        baseline_sha256=sha(d / "baseline.npz"),
        gamma_thz=freq.tolist(),
        translation_overlap=np.sum(abs(projection) ** 2, axis=0).tolist(),
    )


def _needs_forces(folder):
    return not ((folder / "raw.npz").is_file() and (folder / "baseline.npz").is_file())


def qualify(rec, calc, out, role, *, adaptive=True, collect=None, get_calc=None):
    """Measure cells in order, deferring even the batched 4³ forces until needed."""
    if not rec["converged"]:
        return dict(decision="nonconverged", reason="relaxation", cells=[])
    adaptive = adaptive and role == "target"
    if collect and not adaptive:
        # Pre-adaptive LowK runs charged both cells even if the 3³ Γ test failed.
        if get_calc and any(_needs_forces(out / f"fc{k}") for k in POLICY["force_cells"]):
            calc = get_calc()
        collect(out, rec, calc)
    cells = []
    for k in POLICY["force_cells"]:
        if get_calc and (adaptive or not collect) and _needs_forces(out / f"fc{k}"):
            calc = get_calc(k)
        if collect and adaptive:
            collect(out, rec, calc, sizes=(k,))
        try:
            cells.append(cell(rec, None if collect else calc, out / f"fc{k}", k, role == "parent"))
        except ValueError as e:
            if str(e) != GAMMA_AMBIGUOUS:
                raise
            return dict(
                decision="inconclusive",
                reason="gamma_translations",
                cells=[],
                completed_cells=cells,
                diagnostic=gamma_diagnostic(rec, out, k),
                **({"skipped_force_cells": [4]} if adaptive and k == 3 else {}),
            )
        if adaptive and k == 3:
            decision, reason = dense.decide(cells, role, POLICY, allow_veto=True)
            if decision != "pending":
                return {"decision": decision, "reason": reason, "cells": cells, "skipped_force_cells": [4]}
    decision, reason = dense.decide(cells, role, POLICY)
    return dict(decision=decision, reason=reason, cells=cells)


def screen_parent(g, calc, out):
    """Relax and screen the source cell, retaining exact parent coordinates."""
    if hasattr(calc, "element"):
        a = atoms(g)
        unsupported = sorted(
            {
                symbol
                for symbol, z in zip(a.get_chemical_symbols(), a.numbers, strict=True)
                if z not in calc.element.zs
            }
        )
        if unsupported:
            raise ValueError(f"TACE-OAM-L does not support {', '.join(unsupported)}.")
    bind(out / "protocol.json", POLICY)
    rec = relax(g, calc, out)
    screen = qualify(rec, calc, out, "parent")
    if screen["decision"] == "qualified":
        screen.update(condition_sha256=sha(out / "parent.json"), spectrum_sha256=sha(out / "spectrum.npz"))
    bind(out / "screen.json", screen)
    return screen
