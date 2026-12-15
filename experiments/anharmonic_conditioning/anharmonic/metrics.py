"""Paired distribution diagnostics. Lower energy scores are better."""

from __future__ import annotations

import torch
from pusher_model.joint_flow import encode_target


def energy_score(samples, truth):
    """For B x D x K ensembles use the off-diagonal estimate of dispersion."""
    d = samples.shape[1]
    if d < 2:
        raise ValueError("Energy score needs at least two draws")
    target_distance = (samples - truth[:, None, :]).norm(dim=-1).mean(1)
    distances = torch.cdist(samples, samples, compute_mode="donot_use_mm_for_euclid_dist")
    return target_distance - distances.sum((1, 2)) / (2 * d * (d - 1))


def scores(samples, batch, *, angles=True):
    """Vector, block, physical RMS, unit-direction and mode-allocation scores.

    samples are unbounded decoded coefficients [view, draw, coefficient].
    Undefined angular diagnostics have an explicit NaN until aggregation.
    """
    target = batch["target"]
    c = torch.cat((target[:, None], samples), 1)
    z = encode_target(c)
    g, b = batch["groups"], batch["basis"]
    sites = b.square().sum((1, 2)) / g.sum((1, 2))
    field = (c @ b.mT).reshape(len(c), c.shape[1], -1, 3)
    lengths = field.norm(dim=-1)
    rms = lengths.norm(dim=-1) / sites.sqrt()[:, None]
    amp = (z.square() @ g.mT).sqrt()

    def score(x):
        return energy_score(x[:, 1:], x[:, 0])

    metrics = dict(
        signed=score(z),
        amplitude=score(amp),
        rms=score(rms[..., None]),
        rms_mean=rms[:, 1:].mean(1),
        rms_target=rms[:, 0],
        rms_mae=(rms[:, 1:] - rms[:, :1]).abs().mean(1),
    )
    if angles:
        unit = c / c.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
        valid = target.norm(dim=-1) > 1.0e-6
        shares = unit.square() @ g.mT
        multi = (g.sum(-1) > 0).sum(-1) >= 2
        cos = (unit[:, 1:] * unit[:, :1]).sum(-1)
        metrics.update(
            direction=score(unit).masked_fill(~valid, torch.nan),
            axis_cos=cos.abs().mean(1).masked_fill(~valid, torch.nan),
            composition=score(shares).masked_fill(~(valid & multi), torch.nan),
        )
    return metrics
