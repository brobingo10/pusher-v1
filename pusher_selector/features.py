"""Gauge-invariant parent, cell, subspace and overlap descriptors."""
import math
from dataclasses import dataclass

import numpy as np

from .space import Space, index

CELL = (
    "log_parent_sites", "log_volume_per_site", "log_mean_mass", "log_deepest_thz",
    "log_unstable_fraction", "log_index", "site_count_squared",
    "log_folded_rank", "log_rank_density", "log_effective_competitors",
    "deepest_relative", "deepest_relative_8", "span_relative", "span_relative_8",
    "mean_relative", "deepest_participation", "log_deepest_peak", "log_relative_mass",
    "log_deepest_rank", "top_period_share", "unstable_power_per_copy",
)
BLOCK = (
    "depth", "depth_4", "depth_16", "log_mass_ratio", "participation", "log_peak",
    "log_rank", "log_period", "self_conjugate", "gamma", "depth_times_log_mass",
)
SET = (
    "log_count", "rank_fraction", "best_depth", "best_depth_8", "rms_depth",
    "depth_spread", "power_fraction", "participation", "log_relative_mass",
    "log_peak", "self_conjugate_share", "gamma_share",
)
OVERLAP = (
    "same_cell", "same_index", "index_ratio", "nested", "common_power",
    "same_leader", "frequency_similarity", "log_mean_competitors", "log_mean_sites",
)


@dataclass(frozen=True)
class Cell:
    key: tuple
    folded: tuple
    x: np.ndarray
    blocks: np.ndarray
    weights: dict
    leader: int


def describe(space: Space, key, folded):
    """Describe an HNF by its entire folded spectrum, independent of how it was found."""
    ids = np.asarray(folded)
    deepest = space.depth.max()
    freq = space.depth[ids]
    lead = int(ids[freq.argmax()])
    size = index(key)
    rank = space.rank[ids]
    d = space.depth[lead] / deepest
    ratio = freq / space.depth[lead]
    order = np.array([space.waves[i][3] for i in ids])
    masses = np.log(space.effective_mass[ids] / space.mean_mass)
    # Include the weakest wave needed to generate the cell. A deep Γ
    # instability is periodic in every cell and cannot distinguish them alone.
    span = space.depth[space.span(folded)[-1]] / deepest
    weights = rank * ratio**4
    weights /= weights.sum()
    competitors = 1/(weights @ weights)
    x = np.array([
        math.log(space.n), math.log(space.volume), math.log(space.mean_mass), math.log(deepest),
        math.log(space.fraction + 1.e-5), math.log(size), (space.n*size/20)**2,
        math.log(rank.sum()), math.log(rank.sum()/(space.n*size)), math.log(competitors),
        d, d**8, span, span**8, ratio.mean(), space.participation[lead],
        math.log(space.peak[lead]), math.log(space.effective_mass[lead]/space.mean_mass),
        math.log(space.rank[lead]), space.waves[lead][3]/size,
        math.log1p(rank @ (freq/deepest)**4 / size),
    ])
    blocks = np.column_stack([ratio, ratio**4, ratio**16, masses, space.participation[ids],
                              np.log(space.peak[ids]), np.log(rank), np.log(order), order <= 2,
                              order == 1, ratio*masses])
    return Cell(key, folded, x, blocks, dict(zip(folded, weights, strict=True)), lead)


def selection_features(space: Space, cell, choices):
    """Pool block descriptors over sets, with no dependence on their internal order."""
    offsets = {v: k for k, v in enumerate(cell.folded)}
    # Packed reductions work for arbitrary-sized training sets as well as joint triples.
    count = np.array([len(c) for c in choices])
    begin = count.cumsum() - count
    flat = [i for c in choices for i in c]
    blocks = cell.blocks[[offsets[i] for i in flat]]
    best = np.maximum.reduceat(blocks[:, 0], begin)
    mean = np.add.reduceat(blocks, begin, axis=0) / count[:, None]
    power = np.add.reduceat([cell.weights[i] for i in flat], begin)
    return np.column_stack([
        np.log(count), np.add.reduceat(space.rank[flat], begin)/space.rank[list(cell.folded)].sum(),
        best, best**8, np.sqrt(np.add.reduceat(blocks[:, 0]**2, begin)/count),
        best-np.minimum.reduceat(blocks[:, 0], begin), power,
        mean[:, 4], mean[:, 3], mean[:, 5], mean[:, 8], mean[:, 9],
    ])


def overlap(space: Space, a, b):
    """Symmetric predictors for landing in the same minimum given two successes."""
    m, n = index(a.key), index(b.key)
    common = a.weights.keys() & b.weights.keys()
    fa, fb = space.depth[a.leader], space.depth[b.leader]
    return (a.key == b.key, m == n, min(m, n)/max(m, n),
            len(common) == min(len(a.folded), len(b.folded)),
            sum(min(a.weights[i], b.weights[i]) for i in common),
            a.leader == b.leader, math.exp(-10*abs(math.log(fa/fb))),
            .5*(a.x[9]+b.x[9]), math.log(space.n*math.sqrt(m*n)))
