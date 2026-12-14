"""Flow matching in the full real coefficient space of selected soft modes."""
from dataclasses import dataclass
import math

from ase.neighborlist import primitive_neighbor_list
import numpy as np
import torch
from torch import nn

from .flow_matching import FLOW_SETTINGS, FlowContext, FlowMatchingGenerator
from .soft_mode_flow import DescriptorPool

JOINT_FORMAT = "pusher-joint-coefficients-v1"
JOINT_SETTINGS = dict(path="linear-scaled-source-to-asinh-coefficients",
                      target_scale_angstrom=.10, max_rms_angstrom=.25,
                      max_site_angstrom=.50, orthogonal_decay=2.,
                      bond_cutoff_angstrom=4., feature_clip=4.)
N_STATIC = 9


def coordinates(cell, descriptors):
    """Primal/dual maps, mode descriptors and directional bond derivatives.

    Use one common scale per eigenspace so a change of standing-wave basis
    acts orthogonally on coefficients, including real/imaginary phase changes.
    """
    root = cell.root_masses
    n = len(root)
    blocks, features = [], []
    ranks = []
    for cart, row in zip(cell.cartesian_bases, cell.descriptors, strict=True):
        rank = cart.shape[-1]
        scale = np.linalg.norm(cart) / math.sqrt(n * rank)
        block = cart / scale
        power = np.square(block).sum((1, 2)) / rank
        mass = (power * root**2).mean()
        freq = abs(row[0])
        features.append([np.log(freq), np.log(mass), np.log(freq**2 * mass),
                         np.log(power.max()), np.log((power**2).mean()),
                         row[7], row[8], rank, row[9]])
        blocks.append(block)
        ranks.append(rank)
    basis = np.concatenate(blocks, axis=-1).reshape(n*3, -1)
    repeated = np.repeat(root, 3)
    weighted = repeated[:, None] * basis
    if np.linalg.matrix_rank(weighted, tol=1.e-8) != basis.shape[1]:
        raise ValueError("Selected modes must be independent")
    dual = np.linalg.pinv(weighted, rcond=1.e-10) * repeated[None, :]
    membership = np.repeat(np.eye(len(ranks)), ranks, axis=1)
    geometry = cell.conditioning["geometry"]
    i, j, delta, d = primitive_neighbor_list(
        "ijDd", (True,)*3, np.array(geometry["lattice_columns_angstrom"]).T,
        np.array(geometry["fractional_coordinates"]), JOINT_SETTINGS["bond_cutoff_angstrom"],
        use_scaled_positions=True)
    vectors = basis.reshape(n, 3, -1)
    # A row maps a coefficient vector to the first-order extension of one bond.
    bonds = np.einsum("ei,eik->ek", delta/d[:, None], vectors[j]-vectors[i])
    # Shorter bonds receive greater weight. Zero rows from padding have no effect.
    weights = np.exp(-2*d)
    weights /= max(weights.sum(), 1.e-12)
    def tensor(x):
        return torch.as_tensor(x, dtype=descriptors.dtype, device=descriptors.device)
    power = tensor(np.stack([(b*b).sum((1, 2))/k for b, k in zip(blocks, ranks, strict=True)]))
    features = torch.cat([tensor(features), descriptors.mean(0).expand(len(ranks), -1),
                          power @ descriptors / n], -1)
    return dict(features=features, groups=tensor(membership), bonds=tensor(bonds),
                weights=tensor(weights), basis=tensor(basis), dual=tensor(dual))


def pad_records(rows):
    """Zero-pad ragged crystal, bond, mode and coefficient dimensions independently."""
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        shape = tuple(map(max, zip(*(v.shape for v in values), strict=True)))
        batch = values[0].new_zeros((len(rows), *shape))
        for i, v in enumerate(values):
            batch[i][tuple(slice(s) for s in v.shape)] = v
        result[key] = batch
    return result


def encode_target(coeff):
    norm = coeff.norm(dim=-1, keepdim=True)
    return coeff * (torch.asinh(norm / JOINT_SETTINGS["target_scale_angstrom"]) /
                    norm.clamp_min(1.e-12))


def decode_target(state):
    norm = state.norm(dim=-1, keepdim=True)
    return state * (JOINT_SETTINGS["target_scale_angstrom"] * norm.sinh() /
                    norm.clamp_min(1.e-12))


def matvec(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def source_coefficients(batch, generator):
    """Sample the law of Pusher's projected source without expanding the ambient mode draws."""
    g, basis = batch["groups"], batch["basis"]
    def normal(shape):
        return torch.randn(shape, device=g.device, dtype=g.dtype, generator=generator)

    modes = g.sum(2).gt(0).sum(1)
    z = normal((len(g), g.shape[-1]))
    # Equivalent to drawing in each mass basis then setting Cartesian RMS to one.
    fields = (g * z[:, None]) @ basis.mT
    n = basis.square().sum((1, 2)) / g.sum((1, 2))
    norms = fields.norm(dim=-1) / n.sqrt()[:, None]
    amps = normal(norms.shape) / (norms.clamp_min(1.e-12) * modes.sqrt()[:, None])
    mode = z * matvec(g.mT, amps)
    noise = matvec(batch["dual"], normal((len(g), basis.shape[1])))
    return mode + noise * (FLOW_SETTINGS["source_isotropic_rms_angstrom"] /
                           (math.sqrt(3) * FLOW_SETTINGS["source_mode_rms_angstrom"]))


class JointVelocity(nn.Module):
    """Predict all signed coefficient velocities in one equivariant set network."""

    def __init__(self, descriptor_dim=64, width=96, *, folded=False):
        super().__init__()
        self.folded = folded
        inputs = 2 * descriptor_dim + N_STATIC
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("stdev", torch.ones(inputs))
        self.static = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, 24))
        local_dim = 24 + 11 + (8 if folded else 0)
        self.local = nn.Sequential(nn.Linear(local_dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(width*2 + 11, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4))

    @torch.no_grad()
    def fit_statistics(self, batch):
        features = batch["features"][batch["groups"].sum(-1) > 0]
        self.mean.copy_(features.mean(0))
        self.stdev.copy_(features.std(0, unbiased=False).clamp_min(1.e-5))

    def forward(self, batch, state, time):
        g = batch["groups"]
        mask = g.sum(-1) > 0
        count = mask.sum(-1, keepdim=True)
        norm = (matvec(g, state.square()) + 1.e-6).sqrt()
        radius = (state.square().sum(-1, keepdim=True) + .0025).sqrt()
        direction = state / radius
        # Contract the whole state with each signed bond extension. Backprojecting
        # nonlinear functions can rotate a degenerate mode and change relative signs.
        bonds = batch["bonds"]
        strain = matvec(bonds, direction)
        bounded = strain / (1 + strain.square()).sqrt()
        response = torch.stack([bounded, bounded.square(), bounded.pow(3)], -1)
        cov = bonds.mT @ (response * batch["weights"].unsqueeze(-1))
        unit = state / matvec(g.mT, norm + .04).clamp_min(.04)
        overlap = g @ (unit.unsqueeze(-1) * cov)
        clock = torch.stack([time, (time * math.pi).sin(), (time * math.pi).cos()], -1)
        dyn = torch.cat((torch.stack([norm, norm / radius, radius.expand_as(norm),
                                      count.expand_as(norm).log(), (norm + .01).log()], -1),
                         overlap, clock[:, None].expand(-1, g.shape[1], -1)), -1)
        limit = JOINT_SETTINGS["feature_clip"]
        features = ((batch["features"] - self.mean) / self.stdev).clamp(-limit, limit)
        # Keep the nine physical inputs competitive with 128 TACE channels on small data.
        features = torch.cat([2. * features[..., :N_STATIC], .1 * features[..., N_STATIC:]], -1)
        local = [self.static(features), dyn]
        if self.folded:
            # Large folded cells have many weak competitors. Express each mode's
            # frequency relative to the deepest and amplitude relative to equal sharing.
            log_freq = batch["features"][:, :, 0].masked_fill(~mask, -torch.inf)
            relative = (log_freq - log_freq.amax(1, keepdim=True)).exp()
            scaled = norm * count.sqrt()
            share = scaled / radius
            local.append(torch.stack([relative, relative**4, relative**12, relative*share,
                                      scaled, (scaled+.01).log(), share, (share-1).tanh()], -1))
        hidden = self.local(torch.cat(local, -1))
        pooled = (hidden * mask.unsqueeze(-1)).sum(1, keepdim=True) / count.unsqueeze(-1)
        gates = self.head(torch.cat([hidden, pooled.expand_as(hidden), dyn], -1))
        axes = torch.cat([unit.unsqueeze(-1), cov], -1)
        return ((g.mT @ gates) * axes).sum(-1)


def transport(velocity, batch, state, *, work=None):
    steps = FLOW_SETTINGS["steps"]
    for i in range(steps):
        time = state.new_full((len(state),), i/steps)
        state = state + velocity(batch, state, time) / steps
    if work is not None:
        work["network_evaluations"] = work.get("network_evaluations", 0) + steps
    return state


def proposal_coefficients(batch, state):
    """Bound only the decoded proposal. Preserve every coefficient ratio."""
    return limit_coefficients(batch, decode_target(state))


def limit_coefficients(batch, coeff):
    """Apply the proposal limits to a physical coefficient vector in Å."""
    field = matvec(batch["basis"], coeff).reshape(len(coeff), -1, 3)
    lengths = field.norm(dim=-1)
    n = batch["basis"].square().sum((1, 2)) / batch["groups"].sum((1, 2))
    rms = lengths.norm(dim=-1) / n.sqrt()
    ratio = torch.maximum(rms / JOINT_SETTINGS["max_rms_angstrom"],
                          lengths.amax(-1) / JOINT_SETTINGS["max_site_angstrom"])
    return coeff / ratio.clamp_min(1.)[:, None]


@dataclass
class JointContext(FlowContext):
    joint: dict


class JointFlow(FlowMatchingGenerator):
    def __init__(self, embedding, config, *, folded=False):
        nn.Module.__init__(self)
        self.folded = folded
        self.config = config
        self.backbone = embedding
        self.adapter = DescriptorPool()
        self.velocity = JointVelocity(embedding.output_dim, config.width, folded=folded)

    def encode_descriptors(self, batch, cells, descriptors):
        ctx = super().encode_descriptors(batch, cells, descriptors)
        rows = [coordinates(c, d) for c, d in zip(cells, descriptors.split(ctx.site_counts), strict=True)]
        return JointContext(**vars(ctx), joint=pad_records(rows))

    def integrate(self, context, start, *, work=None, coefficients=None):
        """Optionally retain signed coefficient tensors, zero-padded for mixed batches."""
        data = context.joint
        padded = nn.utils.rnn.pad_sequence([s.flatten() for s in start.split(context.site_counts)],
                                           batch_first=True)
        source = matvec(data["dual"], padded)
        state = transport(self.velocity, data, source / FLOW_SETTINGS["source_mode_rms_angstrom"], work=work)
        final = proposal_coefficients(data, state)
        if coefficients is not None:
            coefficients.update(source=source, decoded=decode_target(state), proposal=final)
        steps = FLOW_SETTINGS["steps"]
        decay = (1 - JOINT_SETTINGS["orthogonal_decay"] / steps)**steps
        field = matvec(data["basis"], final) + decay * (padded - matvec(data["basis"], source))
        return context.centered(torch.cat([v[:3*n].reshape(n, 3)
                                           for v, n in zip(field, context.site_counts, strict=True)]))
