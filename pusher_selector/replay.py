"""Exact four-draw replay *restricted to observed actions*, without new physics."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np
from scipy.special import softmax

from .features import CELL, describe
from .fit import predict
from .policy import log_counts, mode_scores, novelty
from .space import index


@lru_cache(maxsize=32)
def _histories(n, count):
    # Both penalties are sums over previous draws. Enumerate count vectors
    # rather than the exponentially many permutations of each such history.
    histories = []
    for t in range(count):
        counts = np.array([np.bincount(seq, minlength=n)
                           for seq in combinations_with_replacement(range(n), t)])
        ranks = {tuple(v): k for k, v in enumerate(counts)}
        transitions = None
        if t:
            transitions = np.array([[ranks[tuple(c+d)] for d in np.eye(n, dtype=int)]
                                    for c in histories[-1][0]])
        histories.append((counts, transitions))
    return histories


def logged(family, model, settings, *, primary_only=False, count=4):
    """Integrate over all histories and the empirical outcome law of each choice.

    This evaluates reallocation among actions with support. It neither assigns
    outcomes to untried choices nor estimates causal effects of the new policy.
    """
    space = family.space
    records = defaultdict(lambda: defaultdict(list))
    for t in family.trials:
        ids = t["ids"]
        if (not primary_only or not t["stage"]) and len(ids) <= 3:
            records[space.key(ids)][ids].extend(t["labels"])
    if not records:
        return None
    # Average repeated trajectories of a given unordered mode set.
    cells = [describe(space, h, space.folded(h)) for h in sorted(records)]
    sizes = [index(c.key) for c in cells]
    choices = [sorted(records[c.key]) for c in cells]
    actions = [ids for lst in choices for ids in lst]
    n = len(actions)
    k = len(settings)
    group = np.repeat(np.arange(len(cells)), list(map(len, choices)))
    offsets = np.r_[0, np.cumsum(list(map(len, choices)))[:-1]]
    p = np.array([np.bincount(records[space.key(ids)][ids], minlength=len(family.targets)+1)[1:]
                  / len(records[space.key(ids)][ids]) for ids in actions])
    strict = np.array([d["strict"] for d in family.targets], dtype=float)
    sites = np.array(sizes)*space.n
    if not p.any():
        return np.zeros((k, 4))
    cell = predict(model["cell"], np.stack([c.x for c in cells]))
    mode, power = [np.concatenate(arr) for arr in zip(*[mode_scores(model, space, c, subset)
                               for c, subset in zip(cells, choices, strict=True)], strict=True)]
    same = np.stack([novelty(model, space, cells, c) for c in cells])[group]
    sim = np.array([[-len(set(a)&set(b))/len(set(a)|set(b)) if group[i] == group[j] else 0.
                     for j, b in enumerate(actions)] for i, a in enumerate(actions)])
    cell_base = -log_counts(sizes)
    mode_base = -np.concatenate([log_counts(list(map(len, subset))) for subset in choices])
    zc, zm, repulsion = [], [], []
    baseline = np.array([spec.get("control") == "unlearned" for spec in settings])
    for spec in settings:
        if spec.get("control") == "uniform":
            zc.append(np.log(np.bincount(group)))
            zm.append(np.zeros(n))
        elif spec.get("control") == "deepest":
            strongest = np.array([max(space.depth[list(a)]) for a in actions])
            good = (strongest >= strongest.max() - 1.e-6)
            zc.append(np.log(np.maximum(1.e-12, np.add.reduceat(good.astype(float), offsets))))
            zm.append(np.where(good, 0., -40.))
        else:
            prior = (cell_base - spec["cost"]*np.log1p((sites/16.)**2)
                      + spec.get("span", 0.)*np.log([c.x[CELL.index("span_relative")] for c in cells])
                      - spec.get("index", 0.)*np.log(sizes))
            if spec.get("control") == "unlearned":
                zc.append(prior)
                zm.append(mode_base)
            else:
                zc.append(prior + spec["cell_scale"]*cell)
                zm.append(mode_base + spec["mode_scale"]*mode + spec["power_weight"]*np.log(power))
        repulsion.append(spec.get("repulsion", 0.))
    zc, zm, repel = np.asarray(zc), np.asarray(zm), np.asarray(repulsion)
    outcomes = np.zeros((k, 4))
    mass = np.ones((k, 1))
    joint = None
    for counts, transitions in _histories(n, count):
        if transitions is not None:
            if joint is None:
                raise ValueError("Expected the empty history first")
            mass = np.array([np.bincount(transitions.ravel(), m.ravel(), minlength=len(counts))
                             for m in joint])
        correction = repel[:, None, None]*(counts @ same)
        if baseline.any():
            correction[baseline] = -repel[baseline, None, None]*np.add.reduceat(counts, offsets, axis=-1)
        pc = softmax(zc[:, None] + correction, axis=-1)
        pm = np.exp(zm[:, None] + repel[:, None, None]*(counts @ sim))
        pm /= np.add.reduceat(pm, offsets, axis=-1)[..., group]
        joint = mass[:, :, None]*pc[..., group]*pm
        missed = (1-p)[None, :, :]**counts[:, :, None]
        hits = joint @ p
        new = (hits * missed.prod(axis=1)).sum(axis=1)
        outcomes[:, 0] += new @ strict
        outcomes[:, 1] += new.sum(axis=1)
        outcomes[:, 2] += hits.sum(axis=(1, 2))
        outcomes[:, 3] += hits.sum(axis=1) @ strict
        if not np.allclose(joint.sum((1, 2)), 1.):
            raise ValueError("Replay probability mass was not conserved")
    return outcomes
