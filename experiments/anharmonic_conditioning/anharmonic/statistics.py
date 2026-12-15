"""Paired cluster summaries shared by the coefficient and physical studies."""

from __future__ import annotations

import numpy as np

RESAMPLES = 20000
SEED = 911


def weights_for_clusters(clusters, n=RESAMPLES, seed=SEED):
    """Resample cluster identifiers with replacement, not attempts or Monte Carlo draws."""
    ids, lookup = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=n)[:, lookup]


def interval(x):
    finite = x[np.isfinite(x)]
    return np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None


def paired_means(base, new, clusters, *, weights=None):
    base, new = np.asarray(base), np.asarray(new)
    valid = np.isfinite(base) & np.isfinite(new)
    if not valid.any():
        return None
    if weights is None:
        weights = weights_for_clusters(np.asarray(clusters)[valid])
    else:
        weights = weights[:, valid]
    diff = (new - base)[valid]
    denom = weights.sum(1)
    ok = denom > 0
    means = (weights @ diff)[ok] / denom[ok]
    return dict(
        n=int(valid.sum()),
        baseline=float(base[valid].mean()),
        conditioned=float(new[valid].mean()),
        delta=float(diff.mean()),
        interval=interval(means),
    )
