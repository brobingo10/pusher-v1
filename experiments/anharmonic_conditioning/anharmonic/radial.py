"""Untrained amplitude-only control. One query pair per v1 decoded ray.

This interpretable comparator uses the production velocity, and does not
change either the source or the final soft direction. The primary conditioned
model in sampling.py does not use this readout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from pusher.runtime import JOINT_SHA, Session, native_backend
from pusher_model.inference import flow_numerics, load_snapshot_flow
from pusher_model.joint_flow import JOINT_SETTINGS, JointContext, JointFlow, matvec

from .probes import SETTINGS, displacements, evaluate_forces, fixed_query
from .sampling import solve_coefficients

RADIAL = "pusher-quartic-readout-v1"


def turning_point(s, b, c, cap):
    """First positive root of s + b*r + c*r**2 with negative slope, or the cap."""
    if not all(map(math.isfinite, (s, b, c, cap))) or s <= 0 or cap <= 0:
        raise ValueError("Invalid projected force or readout cap")
    d = b * b - 4 * s * c
    if d <= 0:
        return cap
    root = math.sqrt(d)
    if b < 0:
        radius = 2 * s / (root - b)
    elif c < 0:
        radius = (root + b) / (-2 * c)
    else:
        return cap
    return min(radius, cap)


def fitted_radius(query, forces):
    if len(query.radius) != 1:
        raise ValueError("One directed ray per draw required")
    a, s = float(query.radius[0]), float(query.stiffness[0])
    field = query.field[0]
    f = np.asarray(forces, dtype=float)
    if f.shape != (2, *field.shape) or not np.isfinite(f).all():
        raise ValueError("Invalid signed pair")
    plus, minus = ((f - query.baseline) * field).sum(2).mean(1)
    b = float((plus + minus) / (2 * a**2))
    c = float(((plus - minus) * 0.5 - s * a) / a**3)
    peak = np.linalg.norm(field, axis=1).max()
    cap = min(JOINT_SETTINGS["max_rms_angstrom"], float(JOINT_SETTINGS["max_site_angstrom"] / peak))
    r = turning_point(s, b, c, cap)
    return dict(radius=r, cap=cap, probe_radius=a, s=s, b=b, c=c)


@dataclass
class RadialContext(JointContext):
    cells: list


class RadialJointFlow(JointFlow):
    def __init__(self, reference, batch_size):
        super().__init__(reference.backbone, reference.config)
        self.velocity = reference.velocity
        self.batch_size = batch_size
        self.backbone.model.reset_target_property(["energy"])

    def encode_descriptors(self, batch, cells, descriptors):
        context = super().encode_descriptors(batch, cells, descriptors)
        return RadialContext(**vars(context), cells=cells)

    def integrate(self, context, start, *, work=None, coefficients=None, solver=None):
        coeff = {}
        if solver is None:
            field = super().integrate(context, start, work=work, coefficients=coeff)
        else:
            field = solve_coefficients(self.velocity, context, start, solver, work=work, coefficients=coeff)
        original = coeff["proposal"]
        readout = torch.zeros_like(original)
        info = []
        for i, cell in enumerate(context.cells):
            n = context.site_counts[i]
            k = int(context.joint["groups"][i].sum().item())
            b = context.joint["basis"][i, : 3 * n, :k].detach().double().cpu().numpy()
            x = original[i, :k].detach().double().cpu().numpy()
            rms = float(np.linalg.norm(b @ x) / math.sqrt(n))
            if not rms > 1.0e-12:
                raise ValueError("Unresolved v1 soft direction")
            query = fixed_query(cell, (x / rms)[None], b)
            forces = evaluate_forces(
                self.backbone, displacements(cell, query), start.device, batch_size=self.batch_size
            )
            case = fitted_radius(query, forces)
            readout[i, :k] = original[i, :k] * (case["radius"] / rms)
            info.append(dict(case, v1_rms=rms))
        if coefficients is not None:
            coefficients.update(coeff, proposal=readout, v1_proposal=original)
        if work is not None:
            work.update(
                force_probe_evaluations=2 * len(info),
                force_probe_atoms=2 * sum(context.site_counts),
                quartic=info,
                probe_cache_hit=False,
                probe_radii_angstrom=[[u["probe_radius"]] for u in info],
                probe_stiffness_ev_a2=[[u["s"]] for u in info],
            )
        delta = matvec(context.joint["basis"], readout - original)
        return context.centered(
            field
            + torch.cat([d[: 3 * n].reshape(n, 3) for d, n in zip(delta, context.site_counts, strict=True)])
        )


class RadialSession(Session):
    def __init__(self, config, *, probe_batch_size=SETTINGS["batch_size"]):
        super().__init__(config)
        if self.checkpoint_digest != JOINT_SHA or config.generator != "flow" or self.strategy != "portfolio":
            raise ValueError("Expected the v1 Portfolio control")
        self.probe_batch_size = probe_batch_size

    @cached_property
    def model(self):
        with native_backend(), flow_numerics(self.device):
            ref = load_snapshot_flow(self.config.checkpoint, self.config.tace, self.device)
            return RadialJointFlow(ref, self.probe_batch_size).to(self.device).eval()

    @cached_property
    def identity(self):
        conditioning = dict(
            format=RADIAL,
            variant="quartic",
            control="measured",
            settings=SETTINGS,
            runtime_batch_size=self.probe_batch_size,
            query="decoded-soft-ray",
        )
        return dict(super().identity, conditioning=conditioning)
