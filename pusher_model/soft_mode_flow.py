"""Conditional radial transport within the selected unstable phonon subspace."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import torch
from torch import nn

from .anharmonic import PROBE_SETTINGS, measure_response
from .flow_matching import FLOW_SETTINGS, FlowContext, FlowMatchingGenerator
from .geometry import group_mean
from .model import mlp


MODE_FLOW_FORMAT = "pusher-soft-mode-flow-v1"
MODE_FLOW_SETTINGS = dict(orthogonal_decay=2., feature_clip=5., radius_scale_angstrom=0.10)


@dataclass
class ModeContext(FlowContext):
    # Negative Cartesian Hessian compressed to the mass-orthonormal mode basis.
    stiffness: list[torch.Tensor]
    probe: Callable | None = None
    draw_features: torch.Tensor | None = None


def projected_stiffness(cell, factors):
    """Use every mapped IFC, including images outside the neural neighbor cutoff."""
    root, q = factors
    u = (q / root[:, None]).detach().double().cpu().numpy().reshape(-1, 3, q.shape[1])
    blocks = cell.conditioning["ifc_graph"]
    i = np.asarray(blocks["center"], dtype=int)
    j = np.asarray(blocks["neighbor"], dtype=int)
    phi = np.asarray(blocks["phi_eV_per_angstrom2"], dtype=float).reshape(-1, 3, 3)
    h = np.einsum("eik,eij,ejl->kl", u[i], phi, u[j], optimize=True)
    return q.new_tensor(-0.5 * (h + h.T))


class DescriptorPool(nn.Module):
    def encode(self, batch, descriptors):
        graph = batch.parent
        return descriptors, group_mean(descriptors, graph.node_batch, len(graph.lattice))


class RadialVelocity(nn.Module):
    """Predict a signed speed in Å per unit time along the instantaneous mode direction."""
    def __init__(self, descriptor_dim=64, width=96, *, force_probes=None):
        super().__init__()
        if force_probes not in (None, "measured", "masked"):
            raise ValueError("Unknown force probe conditioning")
        self.force_probes = force_probes
        inputs = 2 * descriptor_dim + 5
        self.response_dim = len(PROBE_SETTINGS["features"]) if force_probes else 0
        self.register_buffer("mean", torch.zeros(inputs + self.response_dim))
        self.register_buffer("stdev", torch.ones(inputs + self.response_dim))
        self.condition = mlp(inputs, width, width)
        self.speed = nn.Sequential(nn.Linear(width + 4, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        # Construct after the shared layers to preserve their seeded initialization.
        # Zero input is an exact no-op for the masked control.
        if force_probes:
            self.response = nn.Sequential(nn.Linear(self.response_dim, width, bias=False), nn.SiLU(),
                                          nn.Linear(width, width, bias=False))

    def _inputs(self, features):
        # Keep the control blind even when passed a shared, unmasked training cache.
        if self.force_probes == "masked":
            features = features.clone()
            features[:, -self.response_dim:] = 0
        return features

    @torch.no_grad()
    def fit_statistics(self, features):
        features = self._inputs(features)
        self.mean.copy_(features.mean(dim=0))
        self.stdev.copy_(features.std(dim=0, unbiased=False).clamp_min(1.e-5))

    def radial(self, features, radius, t):
        limit = MODE_FLOW_SETTINGS["feature_clip"]
        scale = MODE_FLOW_SETTINGS["radius_scale_angstrom"]
        normalized = ((self._inputs(features) - self.mean) / self.stdev).clamp(-limit, limit)
        if self.response_dim:
            parent = self.condition(normalized[:, :-self.response_dim])
            h = parent + self.response(normalized[:, -self.response_dim:])
        else:
            h = self.condition(normalized)
        clock = torch.stack((torch.asinh(radius / scale), t, torch.sin(torch.pi*t),
                             torch.cos(torch.pi*t)), dim=1)
        return scale * self.speed(torch.cat((h, clock), 1)).squeeze(1)

    @staticmethod
    def project(context, positions):
        parallel, curvature = [], []
        for x, (root, q), k in zip(positions.split(context.site_counts), context.mode_factors,
                                    context.stiffness, strict=True):
            c = q.T @ (root * x.flatten())
            p = ((q @ c) / root).reshape_as(x)
            parallel.append(p)
            curvature.append((c @ k @ c) / p.square().sum().clamp_min(1.e-16))
        parallel = torch.cat(parallel)
        groups = context.graph.node_batch
        count = len(context.site_counts)
        radius = group_mean(parallel.square().sum(1, keepdim=True), groups, count).flatten().sqrt()
        direction = parallel / radius.clamp_min(1.e-8)[groups, None]
        return parallel, radius, direction, torch.stack(curvature)

    def direction_features(self, context, direction, stiffness):
        groups = context.graph.node_batch
        count = len(context.site_counts)
        power = direction.square().sum(dim=1)
        active = group_mean(context.nodes * power[:, None], groups, count)
        peak = torch.stack([p.max() for p in power.split(context.site_counts)])
        mass = group_mean((context.site_masses * power)[:, None], groups, count).flatten()
        fourth = group_mean(power.square()[:, None], groups, count).flatten()
        moments = torch.stack((stiffness, mass, fourth, peak), dim=1)
        slope = group_mean((context.graph.forces * direction).sum(1, keepdim=True), groups, count)
        features = torch.cat((context.pooled, active, moments.clamp_min(1.e-6).log(),
                              torch.asinh(slope / 1.e-4)), dim=1)
        if self.force_probes == "measured":
            response = context.probe(direction, stiffness, slope.flatten())
            return torch.cat((features, response), dim=1)
        if self.force_probes == "masked":
            return torch.cat((features, features.new_zeros(count, self.response_dim)), dim=1)
        return features

    def forward(self, context, positions, time):
        groups = context.graph.node_batch
        parallel, radius, direction, stiffness = self.project(context, positions)
        features = context.draw_features
        if features is None:
            features = self.direction_features(context, direction, stiffness)
        speed = self.radial(features, radius, time)
        # Keep the sampled orientation even when an Euler step would cross the saddle.
        speed = speed.clamp_min(-.95 * radius * FLOW_SETTINGS["steps"])
        transverse = positions - parallel
        return context.centered(direction * speed[groups, None] - MODE_FLOW_SETTINGS["orthogonal_decay"] * transverse)


class SoftModeFlow(FlowMatchingGenerator):
    """Keep Pusher's source, site map, centering and solver. Transport along the sampled soft modes."""
    def __init__(self, embedding, config, *, force_probes=None):
        nn.Module.__init__(self)
        self.config = config
        self.backbone = embedding
        self.adapter = DescriptorPool()
        self.velocity = RadialVelocity(self.backbone.output_dim, config.width, force_probes=force_probes)
        if force_probes == "measured":
            self.backbone.model.reset_target_property(["energy"])

    def encode_descriptors(self, batch, cells, descriptors):
        context = super().encode_descriptors(batch, cells, descriptors)
        k = [projected_stiffness(c, factors)
             for c, factors in zip(cells, context.mode_factors, strict=True)]
        probe = (partial(measure_response, self.backbone, tuple(cells))
                 if self.velocity.force_probes == "measured" else None)
        return ModeContext(**vars(context), stiffness=k, probe=probe)

    def integrate(self, context, start, *, work=None):
        if self.velocity.force_probes:
            # Radial transport preserves the projected ray. Scope its measurements
            # to this draw so a reused parent context cannot leak between samples.
            _, _, direction, stiffness = self.velocity.project(context, start)
            features = self.velocity.direction_features(context, direction, stiffness)
            context = replace(context, draw_features=features)
            if work is not None:
                probes = 2 * len(context.site_counts) if context.probe is not None else 0
                work["force_probe_evaluations"] = work.get("force_probe_evaluations", 0) + probes
        return super().integrate(context, start, work=work)
