"""Interface between ASE and the column-lattice geometry used in Pusher archives."""

import numpy as np
from ase.io import read, write

from pusher_model.daughter_physics import geometry_sha256
from pusher_selector.sample import screened_parent

from . import mesh
from .artifacts import bind, load, serialize, sha
from .physics import POLICY, PROTOCOL, atoms, geometry


def read_crystal(path):
    fmt = "cif" if ".cif" in [s.lower() for s in path.suffixes] else "vasp"
    frames = read(path, index=":", format=fmt)
    if len(frames) != 1:
        raise ValueError("Supply exactly one periodic crystal")
    a = frames[0]
    for occupants in a.info.get("occupancy", {}).values():
        if len(occupants) != 1 or next(iter(occupants.values())) != 1:
            raise ValueError("Partial or mixed occupancies are unsupported")
    if a.constraints or not a.pbc.all() or a.cell.rank != 3:
        raise ValueError("Supply an unconstrained, three-dimensionally periodic structure")
    g = geometry(a)
    geometry_sha256(g)
    return g


def write_cif(path, g):
    # Always run physics on the full-precision JSON. CIF is for visualization.
    serialize(path, lambda f: write(f, atoms(g), format="cif"))


def import_parent(source, dest):
    """Freeze a qualified parent without reading any archived daughter data."""
    policy = load(source / "protocol.json")
    screen = load(source / "screen.json")
    if policy != POLICY or screen.get("decision") != "qualified":
        raise ValueError("Expected a qualified parent under the Pusher TACE v1 protocol")
    cells = screen["cells"]
    if (
        [c["force_cell"] for c in cells] != POLICY["force_cells"]
        or any(c["grid"] != [32] * 3 or c["half_mesh"]["grid"] != [16] * 3 for c in cells)
        or mesh.decide(cells, "parent", POLICY) != ("qualified", screen["reason"])
    ):
        raise ValueError("Inconsistent parent screening evidence")
    bind(dest / "protocol.json", policy)
    bind(dest / "screen.json", screen)
    for name in ("parent.json", "spectrum.npz"):
        if not (dest / name).exists():
            blob = (source / name).read_bytes()
            serialize(dest / name, lambda f: f.write(blob))
    parent, catalog, _ = screened_parent(dest)
    for name, key in (("parent.json", "condition_sha256"), ("spectrum.npz", "spectrum_sha256")):
        if sha(source / name) != screen[key]:
            raise ValueError(f"Screen digest mismatch for {name}")
    with np.load(dest / "spectrum.npz", allow_pickle=False) as ar:
        if str(ar["reference_protocol"]) != PROTOCOL:
            raise ValueError("Spectrum belongs to a different protocol")
        if str(ar["geometry_sha256"]) != geometry_sha256(parent["geometry"]):
            raise ValueError("Spectrum belongs to another geometry")
    return parent, catalog, screen


PARENT_MATCH = dict(
    ltol=1e-5, stol=0.002, angle_tol=0.001, scale=False, primitive_cell=False, attempt_supercell=False
)


def parent_equivalent(expanded, child):
    # Compare identical generation cells with no primitive reduction. A relaxed
    # soft distortion can be smaller than the grouping tolerance for two minima.
    from pymatgen.core import Structure
    from pymatgen.core.structure_matcher import ElementComparator, StructureMatcher

    def structure(g):
        return Structure(
            np.asarray(g["lattice_columns_angstrom"]).T, g["species"], g["fractional_coordinates"]
        )

    sm = StructureMatcher(comparator=ElementComparator(), **PARENT_MATCH)
    a, b = structure(expanded), structure(child)
    return sm.fit(a, b) or sm.fit(b, a)
