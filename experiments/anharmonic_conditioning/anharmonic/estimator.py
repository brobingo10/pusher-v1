"""Optional inference-time estimator of two unsigned-ray response features."""

from __future__ import annotations

import torch
from torch import nn

from .velocity import RATIO

ESTIMATOR_SETTINGS = dict(
    format="pusher-training-scan-estimator-v1",
    width=96,
    inputs=137,
    channels=["abs_even_parallel", "odd_parallel"],
    scales=[RATIO, RATIO**2],
    clip=4.0,
)


class Estimator(nn.Module):
    def __init__(self):
        super().__init__()
        n, w = ESTIMATOR_SETTINGS["inputs"], ESTIMATOR_SETTINGS["width"]
        self.net = nn.Sequential(nn.Linear(n, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2))
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))
        self.register_buffer("scale", torch.tensor(ESTIMATOR_SETTINGS["scales"]))

    def scaled(self, x):
        lim = ESTIMATOR_SETTINGS["clip"]
        u = ((x - self.mu) / self.sd).clamp(-lim, lim)
        return self.net(torch.cat((u[..., :9] * 2.0, u[..., 9:] * 0.25), dim=-1))

    def forward(self, x):
        y = torch.asinh(self.scaled(x).clamp(-8.0, 8.0).sinh() / self.scale)
        return torch.stack([y[..., 0].abs(), y[..., 1]], -1)
