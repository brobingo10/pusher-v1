"""Worker 10 LowK. Reuse the v1 source distribution without loading a flow."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from pusher_model.daughter_physics import geometry_sha256
from pusher_model.flow_matching import FlowContext, FlowMatchingGenerator, draw_source
from pusher_model.geometry import cell_frame
from pusher_model.saddle_modes import _internal_cartesian, _real_basis
from pusher_selector.sample import fixed
from pusher_selector.space import Space

SOFT_RMS = 0.10


def ranked_in_cell(space, draw):
    """Keep shared modes in their original slots so they receive the same random draws."""
    if space.key(draw.ids) != draw.key:
        raise ValueError("Portfolio mode set disagrees with its generation matrix")
    eligible = sorted(space.folded(draw.key), key=lambda j: (-space.depth[j], j))
    if not set(draw.ids) <= set(eligible):
        raise ValueError("Incompatible Portfolio selection")
    ranked = eligible[: len(draw.ids)]
    vacancies = iter(i for i in ranked if i not in draw.ids)
    slots = tuple(i if i in ranked else next(vacancies) for i in draw.ids)
    return eligible, slots


def lift(cell, catalog, ids):
    """Rebuild whole standing-wave bases in the original ordered, possibly nonminimal cell."""
    n = len(catalog.species)
    images = np.asarray(cell.selection["source_image"])
    copies = images[::n]
    if not np.array_equal(np.repeat(copies, n, axis=0), images):
        raise ValueError("Inconsistent parent image ordering")
    mass = tuple(_real_basis(catalog.modes[i], catalog.frac, copies)[0] for i in ids)
    cart = tuple(_internal_cartesian(b, cell.root_masses) for b in mass)
    return replace(cell, cartesian_bases=cart, _mass_bases=mass, selection={"mode_ids": list(ids)})


def _context(cell, device):
    g = cell.conditioning["geometry"]
    n = len(g["species"])
    graph = SimpleNamespace(
        node_batch=torch.zeros(n, dtype=torch.long, device=device),
        lattice=torch.tensor([g["lattice_columns_angstrom"]], dtype=torch.float32, device=device),
        frac=torch.tensor(g["fractional_coordinates"], dtype=torch.float32, device=device),
    )
    root = torch.tensor(cell.root_masses, dtype=torch.float32, device=device)
    axes = cell_frame(graph.lattice)[0].float()[graph.node_batch]
    nodes = torch.empty(0, device=device)
    return FlowContext(graph, nodes, None, axes, None, [], root.square(), root.square().sum().view(1), [n])


def rms(v):
    return float(np.linalg.norm(v) / np.sqrt(len(v)))


def project(cell, source):
    """CPU float32 QR and fixed projection, independently checked in mass coordinates."""
    g = cell.conditioning["geometry"]
    n = len(g["species"])
    ctx = _context(cell, torch.device("cpu"))
    scale = torch.tensor(cell.root_masses, dtype=torch.float32).repeat_interleave(3)
    blocks = [x / (np.linalg.norm(x) / math.sqrt(n * x.shape[-1])) for x in cell.cartesian_bases]
    basis = torch.tensor(np.concatenate(blocks, axis=-1).reshape(3 * n, -1), dtype=torch.float32)
    q, _ = torch.linalg.qr(scale[:, None] * basis, mode="reduced")
    ctx.mode_factors = [(scale, q)]
    x = fixed(ctx, torch.as_tensor(source, dtype=torch.float32))
    geometry = dict(g, fractional_coordinates=FlowMatchingGenerator.fractional(ctx, x).tolist())

    cols = np.concatenate(cell.mass_bases, axis=1)
    if np.linalg.matrix_rank(cols) != cols.shape[1]:
        raise ValueError("Dependent LowK modes")
    root = cell.root_masses[:, None]
    coeff = np.linalg.lstsq(cols, (source * root).ravel(), rcond=1e-10)[0]
    parallel = (cols @ coeff).reshape(n, 3) / root
    soft = SOFT_RMS * parallel / rms(parallel)
    expected = soft + (3 / 4) ** 8 * (source - parallel)
    expected -= np.average(expected, axis=0, weights=cell.root_masses**2)
    err = float(abs(x.numpy() - expected).max())
    if not (abs(rms(soft) - SOFT_RMS) < 1e-12 and err < 2e-6 and np.isfinite(x.numpy()).all()):
        raise ValueError("LowK displacement disagrees with independent mass projection")
    return geometry, x.numpy(), err


def _mode_record(catalog, i):
    m = catalog.modes[i]
    return dict(
        id=int(i), frequency_thz=float(m.frequency_thz), q=m.q.tolist(), branches=list(catalog.branches[i])
    )


@torch.inference_mode()
def proposals(parent, plan, seed, device):
    """Consume one NumPy and one device Torch stream across all scheduled draws."""
    catalog = plan.catalog
    space = Space.from_catalog(catalog)
    waves = np.stack([m.q for m in catalog.modes])
    generator = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    small = dict(parent, ifc_graph=None)
    for i, draw in enumerate(plan.draws):
        original = plan.cell(small, draw)
        eligible, ids = ranked_in_cell(space, draw)
        matrix = original.selection["generation_matrix"]
        phases = waves @ np.asarray(matrix)
        folded = np.flatnonzero(np.abs(phases - np.rint(phases)).max(axis=1) < 1e-8)
        if eligible != sorted(folded, key=lambda j: (catalog.modes[j].frequency_thz, j)):
            raise ValueError("Inconsistent commensurability or signed-frequency ordering")
        cell = lift(original, catalog, ids)
        source, amplitudes = draw_source(_context(cell, device), [cell], generator, rng)
        source = source.cpu().numpy()
        geometry, field, error = project(cell, source)
        expanded = cell.conditioning["geometry"]
        yield dict(
            draw=i,
            seed=seed,
            parent=expanded,
            geometry=geometry,
            start_sha=geometry_sha256(geometry),
            parent_sha=geometry_sha256(expanded),
            sites=len(geometry["species"]),
            soft_rms=SOFT_RMS,
            total_rms=rms(field.astype(float)),
            projection_error=error,
            source_cartesian_angstrom=source.tolist(),
            final_cartesian_angstrom=field.tolist(),
            signed_amplitudes_angstrom=amplitudes[0].tolist(),
            network_evaluations=0,
            v1_ids=list(draw.ids),
            top_k=eligible[: len(ids)],
            compatible=len(eligible),
            selection=dict(
                mode_ids=list(ids), generation_matrix=matrix, modes=[_mode_record(catalog, j) for j in ids]
            ),
        )
