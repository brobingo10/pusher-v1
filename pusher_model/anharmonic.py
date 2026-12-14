"""Signed, finite-amplitude force conditioning for a soft-mode trajectory."""
from itertools import batched

import numpy as np
import torch


PROBE_FLOW_FORMAT = "pusher-anharmonic-flow-v1"
PROBE_SETTINGS = dict(radius_angstrom=0.075, max_site_angstrom=0.15,
                      stiffness_floor_ev_a2=1.e-3, features=["even_force", "odd_force"])


def force_response(radius, stiffness, zero, plus, minus):
    """Dimensionless even and odd residuals for a unit-RMS Cartesian direction.

    Forces are projected onto the SAME direction at 0, +a and -a, per site.
    With s = -vᵀΦv/N, the harmonic force is F(0) + s*a. The leading
    anharmonic terms scale as a² and a³. Refer both to a common radius
    because the archived scans can be capped or extended. Reversing the
    direction negates the even component and preserves the odd component.
    """
    even = (plus + minus) * .5 - zero
    odd = (plus - minus) * .5 - stiffness * radius
    scale = radius * stiffness.clamp_min(PROBE_SETTINGS["stiffness_floor_ev_a2"])
    ratio = PROBE_SETTINGS["radius_angstrom"] / radius
    return torch.asinh(torch.stack((even * ratio / scale, odd * ratio.square() / scale), dim=-1))


def signed_forces(samples, sites):
    """Select the second nonzero magnitude on each side of an archived scan."""
    positive = sorted((p["amplitude_A"], p["projected_force_ev_a"]) for p in samples
                      if p["amplitude_A"] > 0)
    negative = sorted((-p["amplitude_A"], p["projected_force_ev_a"]) for p in samples
                      if p["amplitude_A"] < 0)
    if (len(positive) != 4 or len(negative) != 4 or samples[0]["amplitude_A"] != 0
            or [a for a, _ in positive] != [a for a, _ in negative]):
        raise ValueError("Expected a zero reference and four matched pairs of signed probes")
    radius, plus = positive[1]
    return radius, plus / sites, negative[1][1] / sites


def _probe_forces(encoder, geometries, device):
    graph = encoder.prepare(geometries).to(device)
    graph.positions.requires_grad_(True)
    energy = encoder.model(graph)["energy"]
    return -torch.autograd.grad(energy.sum(), graph.positions)[0]


def measure_response(encoder, cells, direction, stiffness, zero):
    """Probe the sampled ray in each mapped parent, once before integration."""
    counts = [len(cell.root_masses) for cell in cells]
    directions = direction.detach().cpu().double().numpy()
    radii, geometries = [], []
    for cell, field in zip(cells, np.split(directions, np.cumsum(counts)[:-1]), strict=True):
        peak = np.linalg.norm(field, axis=1).max()
        radius = min(PROBE_SETTINGS["radius_angstrom"],
                     PROBE_SETTINGS["max_site_angstrom"] / max(peak, 1.e-8))
        radii.append(radius)
        for sign in (1, -1):
            frac = cell.displaced_frac(sign * radius * field)
            geometries.append(dict(cell.conditioning["geometry"], fractional_coordinates=frac))

    # Differentiate only positions on the frozen TACE potential. Build ordinary
    # tensors locally even when the whole sampler is under inference_mode().
    forces = []
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(direction.device.type, enabled=False):
        for chunk in batched(geometries, 4):
            try:
                forces.append(_probe_forces(encoder, chunk, direction.device))
                continue
            except torch.cuda.OutOfMemoryError:
                if len(chunk) == 1:
                    raise
            # Leave the exception handler before retrying so its traceback
            # releases the failed graph. Preserve both signs and their order.
            forces.extend(_probe_forces(encoder, [g], direction.device) for g in chunk)
    pairs = torch.cat(forces).split([2 * n for n in counts])
    projected = torch.stack([(f.view(2, len(v), 3) * v).sum(-1).mean(-1)
                             for f, v in zip(pairs, direction.split(counts), strict=True)])
    if not torch.isfinite(projected).all():
        raise FloatingPointError("Nonfinite projected force at a signed TACE probe")
    return force_response(direction.new_tensor(radii), stiffness, zero, *projected.T)
