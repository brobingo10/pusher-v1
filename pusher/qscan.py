"""CPU sensitivity analysis after the signed forces and primary meshes have been verified."""

import math
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.stats import qmc

from .artifacts import load, sha
from .mesh import grid_offsets, grid_points
from .physics import POLICY, atoms, fd, force_matrix
from .progress import track
from .reduction import verification_record


def probes(centers):
    """Sobol, near-Gamma and local neighborhoods at the two 32-grid minima."""
    offsets = np.asarray([p for p in product((-1, 0, 1), repeat=3) if any(p)])

    def canonical(v):
        return min(tuple((v + 128) % 256 - 128), tuple((-v + 128) % 256 - 128))

    near_gamma = {canonical(v * k) for v in offsets for k in (4, 2, 1)}
    neighbors = {
        canonical(np.rint(q * 256).astype(int) + 4 * v) for v in offsets for q in np.asarray(centers)
    } - near_gamma
    # A minimum on a shifted grid can be exactly one local step from Gamma.
    # Its non-rigid branches were already checked in the primary calculation.
    neighbors.discard((0, 0, 0))
    sobol = qmc.Sobol(3, scramble=True, seed=29).random_base2(9) - 0.5
    return np.vstack(
        (sobol, np.asarray(sorted(near_gamma)) / 256, np.asarray(sorted(neighbors)).reshape(-1, 3) / 256)
    )


@lru_cache(maxsize=1)
def rational_points():
    return np.array(
        [
            np.array(q) / n
            for n in (3, 5, 6, 7)
            for q in product(range(n), repeat=3)
            if math.gcd(n, *q) == 1 and q < tuple(-v % n for v in q)
        ]
    )


def complement(expansion=None):
    """A 64³ mesh beyond the verified 32³ mesh, using one address per inversion pair."""
    q, half = grid_points(64, expansion)
    # Compare q and -q in integer units even on the shifted grids.
    scale = 64 if expansion is None else 64 * round(np.linalg.det(expansion))
    addr = np.rint(q[~half] * scale).astype(int)
    keys = np.ravel_multi_index(addr.T, (scale,) * 3)
    opposite = np.ravel_multi_index((-addr.T) % scale, (scale,) * 3)
    return addr[keys < opposite] / scale


def _unfold(q, expansion):
    """Include all primitive branches of each off-grid probe in the original basis."""
    if expansion is None:
        return q
    points = q @ np.linalg.inv(expansion) + grid_offsets(expansion)[:, None, :]
    return ((points.reshape(-1, 3) + 0.5) % 1) - 0.5


def _minima(ph, q):
    bands = 3 * len(ph.primitive)
    chunk = max(8, min(256, 1024**2 // bands**2))
    low = np.concatenate(
        [
            ph.run_qpoints(q[i : i + chunk]).frequencies.min(axis=1)
            for i in track(range(0, len(q), chunk), "Extra wavevectors", detail=True)
        ]
    )
    if low.shape != (len(q),) or not np.isfinite(low).all():
        raise ValueError("Invalid frequency array at extra wavevectors")
    return low


def _describe(values, q):
    i = int(values.argmin())
    return dict(
        minimum_thz=float(values[i]),
        q=q[i].tolist(),
        negative_points=int((values < 0).sum()),
        evaluations=len(values),
    )


def _scan_cell(folder, rec, record, q, odd):
    k = record["force_cell"]
    path = folder / f"fc{k}" / "raw.npz"
    if sha(path) != record["ifc_sha256"]:
        raise ValueError("Force constants changed during verification")
    g = rec["geometry"]
    ph = fd._phonon(g, atoms(g).get_masses(), force_matrix(rec, k), POLICY)
    with np.load(path, allow_pickle=False) as ar:
        ph.force_constants = ar["compact_fc_conditioned_ev_a2"].copy()
    values = _minima(ph, odd)
    error = float(np.max(np.abs(_minima(ph, -odd[::2048]) - values[::2048])))
    if error >= 2e-5:
        raise ValueError("Frequencies at opposite wavevectors disagree")
    rational = _unfold(rational_points(), rec.get("expansion_matrix"))
    rational_stats = _describe(_minima(ph, rational), rational)
    local = _describe(_minima(ph, q), q)
    grid = _describe(values, odd)
    grid_min = min(record["minimum_frequency_thz"], grid["minimum_thz"])
    return dict(
        force_cell=k,
        ifc_sha256=record["ifc_sha256"],
        study=local,
        rational=rational_stats,
        complement64=grid,
        grid64_thz=grid_min,
        inversion_error_thz=error,
        minimum_thz=min(grid_min, local["minimum_thz"], rational_stats["minimum_thz"]),
    )


def scan_verified(out, groups):
    """Use only strict representatives. The primary decision and exported structures stay unchanged."""
    results = []
    for group in groups:
        if not group["strict"]:
            continue
        folder = out / "evaluation" / str(group["rep"])
        verification = folder / "verification.json"
        if sha(verification) != group["verification_sha256"]:
            raise ValueError("Verification receipt changed")
        rec = verification_record(folder)
        expansion = rec.get("expansion_matrix")
        odd = complement(expansion)
        records = load(verification)["cells"]
        centers = np.asarray([c["minimum_q_fractional"] for c in records])
        if expansion is not None:
            centers = centers @ expansion
        q = _unfold(probes(centers), expansion)
        cells = [_scan_cell(folder, rec, c, q, odd) for c in records]
        value = min(c["minimum_thz"] for c in cells)
        results.append(
            dict(
                rep=group["rep"],
                geometry_sha256=group["geometry_sha256"],
                cells=cells,
                minimum_thz=value,
                nonnegative=value >= 0,
                below_floor=value < POLICY["frequency_floor_thz"],
            )
        )
    return dict(
        report_sha256=sha(out / "report.json"),
        groups=results,
        nonnegative=sum(row["nonnegative"] for row in results),
    )
