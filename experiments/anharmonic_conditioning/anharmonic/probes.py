"""Signed force probes in the *selected* JointFlow basis.

The only PES queries are a pair of unrelaxed structures per ray. The response
is independent of source and time. The Jacobian of u=Bc maps a force back as
B.T @ F, whereas the mass-weighted dual maps a displacement to coefficients.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import batched

import numpy as np
import torch
from pusher_model.anharmonic import PROBE_SETTINGS, _probe_forces

FEATURES = (
    "abs_even_parallel",
    "odd_parallel",
    "even_subspace",
    "odd_subspace",
    "even_cartesian",
    "odd_cartesian",
)
SETTINGS = dict(
    version="signed-subspace-v1",
    **{k: v for k, v in PROBE_SETTINGS.items() if k != "features"},
    ray_seed=78197,
    directions="ambient-mode-projection",
    features=list(FEATURES),
    force_projection="cartesian-work-per-site",
    batch_size=4,
)
PES_KEYS = ("pes_features", "pes_axis", "pes_even", "pes_odd", "pes_mask")


@dataclass
class Query:
    axis: np.ndarray  # [ray, coefficient], unit Cartesian RMS per ray
    field: np.ndarray  # [ray, site, xyz]
    radius: np.ndarray  # [ray], A
    basis: np.ndarray  # [site*3, coefficient]
    harmonic: np.ndarray  # [ray, site, xyz], -Phi v
    baseline: np.ndarray  # [site, xyz]

    @property
    def stiffness(self):
        return (self.field * self.harmonic).sum(-1).mean(-1)


def harmonic_response(graph, fields):
    """Use every multiplicity-weighted block of the *already mapped* parent IFCs."""
    i = np.asarray(graph["center"], dtype=np.int64)
    j = np.asarray(graph["neighbor"], dtype=np.int64)
    phi = np.asarray(graph["phi_eV_per_angstrom2"], dtype=float)
    if graph.get("already_multiplicity_weighted") is not True:
        raise ValueError("Expected mapped Pusher IFC blocks with multiplicities applied")
    n = fields.shape[1]
    matrix = np.zeros((n, n, 3, 3))
    np.add.at(matrix, (i, j), phi)
    return -np.einsum("ijab,mjb->mia", matrix, fields, optimize=True)


def prepare_query(cell, record, *, mixed=False, ray_seed=None):
    """Use one ambient physical field for each eigenspace, independent of column gauge.

    Reuse the same Gaussian variates for different blocks so reordering the
    selected modes just permutes the rays. No random numbers from the flow
    or Portfolio streams are consumed. The optional equal mixture is a
    separate development ablation.
    """
    n = len(cell.root_masses)
    groups = record["groups"].detach().double().cpu().numpy()
    groups = groups[groups.sum(1) > 0]
    k = int(groups.sum())
    basis = record["basis"][: 3 * n, :k].detach().double().cpu().numpy()
    dual = record["dual"][:k, : 3 * n].detach().double().cpu().numpy()
    if len(groups) != len(cell.mass_bases) or not np.allclose(dual @ basis, np.eye(k), atol=2.0e-6):
        raise ValueError("Cell and joint coordinate system disagree")
    # Project ambient rather than coefficient noise for equivariance to
    # rotations/reflections of each degenerate standing-wave basis.
    # Only the offline sensitivity check overrides the pinned field.
    seed = SETTINGS["ray_seed"] if ray_seed is None else ray_seed
    noise = np.random.default_rng(seed).standard_normal((n, 3)) @ cell._frame.T
    cart = np.stack(
        [((q @ (q.T @ noise.ravel())).reshape(n, 3) / cell.root_masses[:, None]) for q in cell.mass_bases]
    )
    cart -= np.average(cart, axis=1, weights=cell.root_masses**2)[:, None, :]
    axis = (cart.reshape(len(cart), -1) @ dual.T) * groups[:, :k]
    lengths = np.linalg.norm(axis @ basis.T, axis=1) / math.sqrt(n)
    if not np.all(lengths > 1.0e-10):
        raise ValueError("Unresolved physical probe direction")
    axis /= lengths[:, None]
    if mixed:
        axis = axis.sum(0, keepdims=True)
        axis *= math.sqrt(n) / np.linalg.norm(axis @ basis.T)
    return fixed_query(cell, axis, basis)


def fixed_query(cell, axis, basis):
    """Package an already normalized ray or bank without consuming a source stream."""
    n = len(cell.root_masses)
    field = (axis @ basis.T).reshape(len(axis), n, 3)
    if not np.allclose(np.square(field).sum(-1).mean(-1), 1.0, rtol=1.0e-6):
        raise ValueError("Expected unit Cartesian RMS for every ray")
    peak = np.linalg.norm(field, axis=-1).max(-1)
    radius = np.minimum(SETTINGS["radius_angstrom"], SETTINGS["max_site_angstrom"] / peak)
    parent = cell.conditioning
    harmonic = harmonic_response(parent["ifc_graph"], field)
    baseline = np.asarray(parent["site_forces_eV_per_angstrom"], dtype=float)
    if baseline.shape != (n, 3) or not all(np.isfinite(x).all() for x in (field, radius, harmonic, baseline)):
        raise ValueError("Missing or nonfinite baseline or mapped probe")
    return Query(axis, field, radius, basis, harmonic, baseline)


def displacements(cell, query):
    for v, a in zip(query.field, query.radius, strict=True):
        for sign in (1, -1):
            frac = cell.displaced_frac(sign * a * v)
            yield dict(cell.conditioning["geometry"], fractional_coordinates=frac)


def evaluate_forces(encoder, geometries, device, *, batch_size=SETTINGS["batch_size"]):
    """Measure native frozen TACE gradients even under an inference-mode caller."""
    if type(batch_size) is not int or not (1 <= batch_size <= SETTINGS["batch_size"]):
        raise ValueError("Invalid force batch size")
    forces = []
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False):
        if any(p.requires_grad for p in encoder.parameters()):
            raise ValueError("Probes require frozen TACE")
        for chunk in batched(geometries, batch_size):
            f = _probe_forces(encoder, chunk, device)
            counts = [len(g["species"]) for g in chunk]
            forces.extend(t.detach().double().cpu().numpy() for t in f.split(counts))
    return forces


def responses(query, forces):
    """Unitless even/odd vector residuals and gauge-invariant per-ray scalars."""
    m, n, _ = query.field.shape
    f = np.asarray(forces, dtype=float)
    if f.shape != (2 * m, n, 3) or not np.isfinite(f).all():
        raise ValueError("Expected two finite force arrays per ray")
    plus, minus = f[::2], f[1::2]
    a = query.radius[:, None, None]
    k = query.stiffness[:, None, None]
    if not np.all(k > 0) or not np.all(a > 0):
        raise ValueError("Expected a positive radius and negative energy curvature")
    scale = a * k.clip(min=SETTINGS["stiffness_floor_ev_a2"])
    q = SETTINGS["radius_angstrom"] / a
    even = ((plus + minus) / 2 - query.baseline) * q / scale
    odd = ((plus - minus) / 2 - a * query.harmonic) * q**2 / scale

    def project(residual):
        flat = residual.reshape(m, -1)
        # These are generalized forces, not coordinates of a displacement.
        coeff = flat @ query.basis / n
        parallel = (coeff * query.axis).sum(-1)
        return coeff, parallel, np.linalg.norm(coeff, axis=-1), np.linalg.norm(flat, axis=-1) / math.sqrt(n)

    e, ep, en, ec = project(even)
    o, op, on, oc = project(odd)
    features = np.arcsinh(np.column_stack([abs(ep), op, en, on, ec, oc]))
    arrays = dict(pes_features=features, pes_axis=query.axis, pes_even=e, pes_odd=o, pes_mask=np.ones(m))
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError("Nonfinite force response")
    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in arrays.items()}


def measure(encoder, cell, record, *, mixed=False, batch_size=SETTINGS["batch_size"]):
    """A fixed bank of unrelaxed probes. No target, source or solver argument."""
    query = prepare_query(cell, record, mixed=mixed)
    device = next(encoder.parameters()).device
    forces = evaluate_forces(encoder, displacements(cell, query), device, batch_size=batch_size)
    return responses(query, forces), dict(
        force_probe_evaluations=len(forces),
        force_probe_atoms=len(forces) * len(cell.root_masses),
        radii_angstrom=query.radius.tolist(),
        stiffness_ev_a2=query.stiffness.tolist(),
    )
