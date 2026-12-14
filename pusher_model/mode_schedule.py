"""Parent-only mode choices for repeated draws from an unstable structure."""
from math import prod

from .saddle_modes import generation_matrix


def _matrix(catalog, ids, cap):
    try:
        return generation_matrix(catalog, ids, max_sites=cap)
    except ValueError as exc:
        if "site budget" not in str(exc).lower():
            raise
        return None


def select_modes(catalog, cap):
    """Take up to three lowest-frequency eigenspaces that fit one commensurate cell."""
    chosen = []
    for i in range(len(catalog.modes)):
        if _matrix(catalog, [*chosen, i], cap) is not None:
            chosen.append(i)
        if len(chosen) == 3:
            break
    return chosen


def mode_schedule(catalog, count=4, max_sites=48):
    """Keep the joint draw, then cover compact periods, distinct cells, and branches.

    The 12-site preference for the additional draws follows the compact acquisition
    scans. Always allow the smallest tractable cell and never exceed max_sites.
    """
    if count < 1 or max_sites < 1:
        raise ValueError("The requested number of draws and site budget must be positive")
    first = tuple(select_modes(catalog, max_sites))
    if not first:
        return []
    if count == 1:
        return [first]
    size = len(catalog.species)
    options = []
    for i in range(len(catalog.modes)):
        matrix = _matrix(catalog, [i], max_sites)
        if matrix is not None:
            period = prod(map(int, matrix.diagonal()))
            options.append((period, tuple(matrix.flat), i))
    limit = max(12, min(p for p, _, _ in options) * size)
    pool = [(p, key, i) for p, key, i in options if p * size <= limit and (i,) != first]
    schedule = [first]
    joint = generation_matrix(catalog, first, max_sites=max_sites)
    periods = {prod(map(int, joint.diagonal()))}
    cells = {tuple(joint.flat)}
    while pool and len(schedule) < count:
        # Catalog order breaks ties by frequency. A different commensurate cell can
        # represent a distortion that the first draw cannot express.
        pick = min(pool, key=lambda v: (v[0] in periods, v[1] in cells, v[0], v[2]))
        period, key, i = pick
        schedule.append((i,))
        periods.add(period)
        cells.add(key)
        pool.remove(pick)
    return [schedule[i % len(schedule)] for i in range(count)]


def folded_modes(catalog, selected, max_sites=48):
    """All archived unstable eigenspaces periodic in the same generation cell."""
    import numpy as np
    matrix = generation_matrix(catalog, selected, max_sites=max_sites)
    phases = np.array([m.q for m in catalog.modes]) @ matrix
    ids = np.flatnonzero(np.abs(phases - np.rint(phases)).max(1) < 1.e-8).tolist()
    if not set(selected).issubset(ids) or not np.array_equal(
            generation_matrix(catalog, ids, max_sites=max_sites), matrix):
        raise ValueError("Folding must preserve the original generation cell")
    return ids
