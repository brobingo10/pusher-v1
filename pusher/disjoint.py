"""Worker 10 disjoint TACE batches. Each daughter has its own ASE optimizer."""

from collections import deque
from contextlib import contextmanager

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from . import variable
from .artifacts import bind, load, serialize
from .physics import POLICY, atoms, fd, force_identity, force_matrix, geometry_sha256, properties
from .progress import task

WIDTH = 16
FC_SITES = 896


def forward(calc, systems):
    """Construct exactly the calculator's graphs and preserve system boundaries."""
    from tace.dataset.graph import from_atoms
    from torch_geometric.data import Batch

    graphs = []
    for a in systems:
        a.info["fidelity_idx"] = calc.fidelity_idx
        graphs.append(
            from_atoms(
                calc.element,
                a,
                calc.cutoff,
                max_neighbors=calc.max_neighbors,
                target_property=calc.target_property,
                embedding_property=calc.embedding_property,
                keyspec=calc.keySpecification,
                training=False,
                neighborlist_backend=calc.neighborlist_backend,
            )
        )
    batch = Batch.from_data_list(graphs)
    cuts = np.cumsum([0] + list(map(len, systems)))
    np.testing.assert_array_equal(batch.ptr.numpy(), cuts)
    pred = calc.model(batch.to(calc.device))
    e, f, s = [pred[k].detach().cpu().numpy() for k in ("energy", "forces", "stress")]
    n = len(systems)
    if e.size != n or f.shape != (cuts[-1], 3) or s.shape not in ((n, 3, 3), (n, 6)):
        raise ValueError("Invalid TACE output shapes")
    if not all(np.isfinite(x).all() for x in (e, f, s)):
        raise ValueError("Nonfinite TACE calculation")
    return list(zip(e.reshape(-1), np.split(f, cuts[1:-1]), s, strict=True))


class _Path:
    """Keep BFGS and SciPy's stochastic matrix-log norm estimator local to each path."""

    def __init__(self, folder, start):
        self.folder = folder
        self.a = atoms(start)
        self.opt = variable._optimizer(self.a)
        self.stream = np.random.RandomState(0).get_state()
        self.trace = dict(
            positions=[], lattice_rows=[], energy_ev=[], forces_ev_a=[], stress_tensile_ev_a3=[]
        )
        self.partial = folder / "partial.npz"
        if self.partial.exists():
            tr = fd._load_npz(self.partial)
            for i, pos in enumerate(tr["positions"]):
                np.testing.assert_allclose(self.a.positions, pos, atol=1e-8, rtol=0)
                np.testing.assert_allclose(self.a.cell.array, tr["lattice_rows"][i], atol=1e-8, rtol=0)
                self.a.set_cell(tr["lattice_rows"][i])
                self.a.set_positions(pos)
                if not self.advance(tr["energy_ev"][i], tr["forces_ev_a"][i], tr["stress_tensile_ev_a3"][i]):
                    raise ValueError("Unexpected termination in a partial trajectory")

    @contextmanager
    def norm_stream(self):
        saved = np.random.get_state()
        np.random.set_state(self.stream)
        try:
            yield
        finally:
            self.stream = np.random.get_state()
            np.random.set_state(saved)

    def advance(self, energy, forces, stress):
        a = self.a
        a.calc = SinglePointCalculator(a, energy=float(energy), forces=forces, stress=stress)
        self.last = properties(a)
        self.trace["positions"].append(a.positions.copy())
        self.trace["lattice_rows"].append(a.cell.array.copy())
        for k in ("energy_ev", "forces_ev_a", "stress_tensile_ev_a3"):
            self.trace[k].append(self.last[k])
        if variable.passed(self.last) or self.opt.nsteps == variable.RECIPE["steps"]:
            return False
        with self.norm_stream():
            self.opt.step()
        self.opt.nsteps += 1
        return True

    def persist(self):
        if self.opt.nsteps and len(self.trace["positions"]) == self.opt.nsteps:
            fd._save_npz(self.partial, self.trace)


def relax(folder, draws, calc):
    """Complete references and variable-cell endpoints before deduplicating any draws."""
    todo = deque()
    references = {}
    for i, draw in enumerate(draws):
        loc = folder / str(i)
        g, parent = draw["geometry"], draw["parent"]
        key, ref = geometry_sha256(g), geometry_sha256(parent)
        if (
            draw["start_sha"] != key
            or draw["parent_sha"] != ref
            or any(parent[k] != g[k] for k in ("species", "lattice_columns_angstrom"))
        ):
            raise ValueError(f"Inconsistent LowK start at {loc}")
        bind(loc / "start.json", dict(geometry=g, sha=key, protocol=variable.CELL_ID))
        path = loc / "reference.json"
        if ref not in references:
            if path.exists():
                references[ref] = load(path)
                if references[ref]["parent"] != parent:
                    raise ValueError("Changed expanded reference")
            else:
                calc.reset()
                references[ref] = dict(parent=parent, **properties(atoms(parent, calc)))
        bind(path, references[ref])
        if not (loc / "relaxed.json").exists():
            todo.append((loc, g))

    with task("Relaxing daughters at zero pressure", len(draws), initial=len(draws) - len(todo)) as advance:
        active = []
        try:
            while todo or active:
                while todo and len(active) < WIDTH:
                    active.append(_Path(*todo.popleft()))
                step = max(p.opt.nsteps for p in active)
                advance(0, description=f"Relaxing daughters · step {step}")
                results = forward(calc, [p.a for p in active])
                pending = []
                for p, values in zip(active, results, strict=True):
                    if p.advance(*values):
                        pending.append(p)
                        if p.opt.nsteps % 50 == 0:
                            p.persist()
                    else:
                        variable.finish(p.a, p.last, p.opt.nsteps, p.trace, calc, p.folder)
                        p.partial.unlink(missing_ok=True)
                        advance()
                active = pending
        finally:
            for p in active:
                if not (p.folder / "relaxed.json").exists():
                    p.persist()


def _displaced(ph, index):
    sc = ph.supercell
    a = Atoms(
        list(sc.symbols), cell=sc.cell, scaled_positions=sc.scaled_positions, masses=sc.masses, pbc=True
    )
    site, offset = divmod(index, 6)
    a.positions[ph.primitive.p2s_map[site], offset // 2] += (-1, 1)[offset % 2] * POLICY[
        "displacement_angstrom"
    ]
    return a


def forces(folder, record, calc, *, sizes=None):
    """Collect signed forces only for the requested cells, retaining per-cell batching."""
    g = record["geometry"]
    if sizes is None:
        sizes = POLICY["force_cells"]
    for k in sizes:
        d = folder / f"fc{k}"
        bind(d / "identity.json", force_identity(record, k))
        if (d / "raw.npz").exists() and (d / "baseline.npz").exists():
            continue
        masses = atoms(g).get_masses()
        matrix = force_matrix(record, k)
        ph = fd._phonon(g, masses, matrix, POLICY)
        fd._site_order(g, ph)
        meter = fd._Meter(d, {})
        fd._baseline(g, masses, calc, d / "baseline.npz", meter)
        nsc = len(ph.supercell)
        if nsc != len(masses) * round(np.linalg.det(matrix)):
            raise ValueError("Unexpected force cell size")
        marker = d / "started.json"
        if not marker.exists():
            meter.charge("phonon_calls")
        bind(marker, dict(force_supercell_sites=nsc))
        files = [d / f"force-{j:05d}.npy" for j in range(len(masses) * 6)]
        todo = [j for j, path in enumerate(files) if not path.exists()]
        width = max(1, min(WIDTH, FC_SITES // nsc))
        with task(
            f"Signed forces · {nsc} atoms", len(files), initial=len(files) - len(todo), detail=True
        ) as advance:
            while todo:
                indices = todo[:width]
                systems = [_displaced(ph, j) for j in indices]
                for _ in indices:
                    meter.charge("force_calls")
                try:
                    if len(indices) == 1 and nsc < 192:
                        systems[0].calc = calc
                        calc.reset()
                        values = [systems[0].get_forces()]
                    else:
                        values = [r[1] for r in forward(calc, systems)]
                except torch.cuda.OutOfMemoryError:
                    if len(indices) == 1:
                        raise
                    width = len(indices) // 2
                    calc.reset()
                    torch.cuda.empty_cache()
                    continue
                for j, value in zip(indices, values, strict=True):
                    array = fd._array(value, (nsc, 3), "signed supercell forces")
                    serialize(files[j], lambda f: np.save(f, array, allow_pickle=False))
                del todo[: len(indices)]
                advance(len(indices))
        fd._signed_ifcs(ph, None, d, POLICY["displacement_angstrom"], meter)
