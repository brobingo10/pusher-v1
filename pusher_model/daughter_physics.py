import hashlib
import json
from collections.abc import Mapping

import numpy as np
from ase.data import atomic_numbers

from . import FREQUENCY_FLOOR_THZ

# Historical import used by archived force readers.
FREQ_FLOOR_THZ = FREQUENCY_FLOOR_THZ


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def geometry_sha256(geometry: Mapping) -> str:
    """Fingerprint the supplied site order, origin, species and column cell using float64 JSON."""
    species = list(geometry["species"])
    a = np.asarray(geometry["lattice_columns_angstrom"], dtype=np.float64)
    s = np.asarray(geometry["fractional_coordinates"], dtype=np.float64)
    if (
        not species
        or any(atomic_numbers.get(z, 0) <= 0 for z in species)
        or a.shape != (3, 3)
        or not np.isfinite(a).all()
        or np.linalg.det(a) <= 0
        or s.shape != (len(species), 3)
        or not ((s >= 0.0) & (s < 1.0)).all()
    ):
        raise ValueError(
            "Expected ordered elemental sites, wrapped fractional positions and a right-handed cell"
        )
    return _digest(
        _canonical(
            dict(species=species, lattice_columns_angstrom=a.tolist(), fractional_coordinates=s.tolist())
        )
    )
