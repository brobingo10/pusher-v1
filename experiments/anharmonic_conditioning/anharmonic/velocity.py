"""An optional PES branch on the original signed coefficient velocity.

One batch of static tensors serves *all* solver calls. This module does not
know how the state was obtained, the step size, or the number of updates.
"""

from __future__ import annotations

import math

import torch
from pusher_model.joint_flow import JOINT_SETTINGS, N_STATIC, JointVelocity, matvec
from torch import nn

from .probes import FEATURES, PES_KEYS, SETTINGS

FORMAT = "pusher-anharmonic-joint-v1"
SCALED = ("scaled", "scaled_vector", "scaled_mix")
MIXED = ("mixed", "scaled_mix")
VARIANTS = ("masked", "scalar", "invariant", "vector", "mixed", *SCALED)
RATIO = JOINT_SETTINGS["max_rms_angstrom"] / SETTINGS["radius_angstrom"]


def probe_batch(data, variant):
    """Select one bank. A mixed experiment uses just one signed pair per cell/set."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown probe variant {variant}")
    batch = {k: v for k, v in data.items() if not k.startswith(("mix_", "pes_"))}
    if variant != "masked":
        prefix = "mix_" if variant in MIXED else ""
        batch.update({k: data[prefix + k] for k in PES_KEYS})
    return batch


def mixed_features(batch):
    """Resolve one mixed ray into invariant mode contributions."""
    g = batch["groups"]
    axis = batch["pes_axis"][:, 0]
    e, o = batch["pes_even"][:, 0], batch["pes_odd"][:, 0]
    power = matvec(g, axis.square()).clamp_min(1.0e-8)
    ratios = torch.stack(
        [
            (matvec(g, axis * e) / power).abs(),
            matvec(g, axis * o) / power,
            (matvec(g, e.square()) / power).sqrt(),
            (matvec(g, o.square()) / power).sqrt(),
        ],
        -1,
    )
    cart = batch["pes_features"][..., -2:].expand(-1, g.shape[1], -1)
    return torch.cat([torch.asinh(ratios), cart], -1)


def response_axes(batch, direction, *, ratio=1.0):
    """Continuous signed response axes, avoiding any choice of basis orientation.

    Under v -> -v, E is even while O and p are odd. Under a coordinate
    rotation the dot product p is invariant and the returned vectors rotate.
    These are learned covariates, not a complete cubic/quartic tensor fit.
    """
    v = batch["pes_axis"]
    p = matvec(v, direction) / v.norm(dim=-1).clamp_min(1.0e-6)
    p = p * batch["pes_mask"]

    def axis(name, exponent):
        y = batch[name] * ratio ** (exponent - 1)
        y = y / (1.0 + y.square().sum(-1, keepdim=True)).sqrt()
        return matvec(y.mT, p.pow(exponent))

    return torch.stack([axis("pes_even", 2), axis("pes_odd", 3)], -1)


class PESVelocity(JointVelocity):
    """v1.0 with additive invariant conditioning and optional extra force axes."""

    def __init__(self, descriptor_dim=64, width=96, *, variant="vector"):
        if variant not in VARIANTS:
            raise ValueError("Incompatible PES velocity")
        # Construct shared layers first to preserve the baseline RNG stream.
        super().__init__(descriptor_dim, width)
        self.variant = variant
        self.use_axes = variant in ("vector", "masked", "scaled_vector", *MIXED)
        inputs = 2 if variant == "scalar" else len(FEATURES)
        self.register_buffer("pes_mean", torch.zeros(inputs))
        self.register_buffer("pes_sd", torch.ones(inputs))
        self.project = nn.Sequential(
            nn.Linear(inputs, 48, bias=False), nn.SiLU(), nn.Linear(48, 24, bias=False)
        )
        if self.use_axes:
            self.overlap = nn.Linear(2, 24, bias=False)
            self.response = nn.Linear(width, 2, bias=False)

    def _invariants(self, batch):
        x = mixed_features(batch) if self.variant in MIXED else batch["pes_features"]
        if self.variant in SCALED:
            # Put the asinh crossover at the v1 RMS limit. A cubic force
            # residual relative to harmonic grows as r, a quartic one as r².
            # This is a scale change only, no extra TACE measurement.
            scale = x.new_tensor([RATIO, RATIO**2] * 3)
            x = torch.asinh(x.sinh() * scale)
        return x[..., : len(self.pes_mean)]

    @torch.no_grad()
    def fit_statistics(self, batch):
        super().fit_statistics(batch)
        if self.variant != "masked":
            mask = (batch["groups"].sum(-1) > 0) & batch["pes_mask"].bool()
            rows = self._invariants(batch)[mask]
            if not len(rows) or not torch.isfinite(rows).all():
                raise ValueError("Missing finite training probes")
            self.pes_mean.copy_(rows.mean(0))
            self.pes_sd.copy_(rows.std(0, unbiased=False).clamp_min(1.0e-5))

    def forward(self, batch, state, time):
        if self.variant == "masked":
            # This path needs no probe keys, initialization or measurements.
            return super().forward(batch, state, time)
        # Non-folded JointVelocity from Pusher v1.0, with additions before
        # local mixing and at the equivariant readout. No change to the path.
        g = batch["groups"]
        mask = g.sum(-1) > 0
        count = mask.sum(-1, keepdim=True)
        norm = (matvec(g, state.square()) + 1.0e-6).sqrt()
        radius = (state.square().sum(-1, keepdim=True) + 0.0025).sqrt()
        direction = state / radius
        bonds = batch["bonds"]
        strain = matvec(bonds, direction)
        bounded = strain / (1 + strain.square()).sqrt()
        response = torch.stack([bounded, bounded.square(), bounded.pow(3)], -1)
        cov = bonds.mT @ (response * batch["weights"].unsqueeze(-1))
        unit = state / matvec(g.mT, norm + 0.04).clamp_min(0.04)
        overlap = g @ (unit.unsqueeze(-1) * cov)
        clock = torch.stack([time, (time * math.pi).sin(), (time * math.pi).cos()], -1)
        dyn = torch.cat(
            (
                torch.stack(
                    [
                        norm,
                        norm / radius,
                        radius.expand_as(norm),
                        count.expand_as(norm).log(),
                        (norm + 0.01).log(),
                    ],
                    -1,
                ),
                overlap,
                clock[:, None].expand(-1, g.shape[1], -1),
            ),
            -1,
        )
        limit = JOINT_SETTINGS["feature_clip"]
        features = ((batch["features"] - self.mean) / self.stdev).clamp(-limit, limit)
        features = torch.cat([2.0 * features[..., :N_STATIC], 0.1 * features[..., N_STATIC:]], -1)
        static = self.static(features)

        available = batch["pes_mask"].unsqueeze(-1).bool()
        standardized = (self._invariants(batch) - self.pes_mean) / self.pes_sd
        static = static + self.project(standardized.clamp(-limit, limit).masked_fill(~available, 0.0))
        if self.use_axes:
            extra = response_axes(batch, direction, ratio=RATIO if self.variant in SCALED else 1.0)
            static = static + self.overlap(g @ (unit.unsqueeze(-1) * extra))

        hidden = self.local(torch.cat([static, dyn], -1))
        pooled = (hidden * mask.unsqueeze(-1)).sum(1, keepdim=True) / count.unsqueeze(-1)
        gates = self.head(torch.cat([hidden, pooled.expand_as(hidden), dyn], -1))
        axes = torch.cat([unit.unsqueeze(-1), cov], -1)
        velocity = ((g.mT @ gates) * axes).sum(-1)
        if self.use_axes:
            velocity = velocity + ((g.mT @ self.response(hidden)) * extra).sum(-1)
        return velocity
