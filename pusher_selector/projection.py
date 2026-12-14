"""Diagnostic power of *known* displacements. Keep this out of generation."""
import numpy as np

from .space import index


def periodic_spectrum(target):
    """Parseval weights of all characters of Z³ / H Z³, including stable modes."""
    old = np.reshape(target["key"], (3, 3))
    order = index(target["key"])
    images = np.asarray(target["images"])
    # H.T is upper triangular. The same diagonal box is a complete set
    # of representatives for its quotient, used here on the reciprocal side.
    p = np.rint(np.linalg.solve(old.T, images.T).T * order).astype(int) % order
    waves = np.exp(-2j*np.pi/order * (p @ images.T)) / np.sqrt(order)
    weights = (abs(waves @ target["field"])**2).sum(axis=1)
    if not np.isclose(weights.sum(), 1., atol=1.e-8, rtol=0):
        raise ValueError("Invalid displacement norm or image representatives")
    return p, order, weights


def periodic(profile, key):
    p, order, weights = profile
    ok = np.all((p @ np.reshape(key, (3, 3))) % order == 0, axis=1)
    return float(weights[ok].sum())


def evaluate(space, target, selections):
    """Rows are draws. Columns are selected, all-folded and purely periodic power."""
    power = dict(zip(target["folded"], target["power"], strict=True))
    spectrum = periodic_spectrum(target)
    rows = []
    for ids in selections:
        key = space.key(ids)
        selected = sum(power.get(i, 0.) for i in ids)
        folded = sum(v for i, v in power.items() if space.key((*ids, i)) == key)
        bound = periodic(spectrum, key)
        if not -1.e-6 <= selected <= folded+1.e-6 <= bound+2.e-6 <= 1+3.e-6:
            raise ValueError("Non-nested projection")
        rows.append((selected, folded, bound))
    return np.asarray(rows)
