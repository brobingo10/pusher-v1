"""Inexpensive bounds for the pinned float32 TACE potential and signed IFC arrays."""

import os
import resource
from bisect import bisect_left
from functools import lru_cache
from math import ceil, isqrt, pi
from pathlib import Path

import numpy as np
import torch

# Must match the two switches in bounded(). See docs/supercell for measurements.
PRODUCT_SITES = 900
INTERACTION_EDGES = 115_000
MODEL = 400 << 20
NODE_KIB = 384
# KiB per directed edge and the allocator reservation multiplier.
SMALL, PRODUCTS, INTERACTIONS = (202, 1.04), (131, 1.04), (57, 1.15)
HOST_BASE = 2600 << 20
RAM_FRACTION = 0.8


def neighbors(parent):
    """Estimate directed neighbors per site at 6 Å from existing shortest-image blocks."""
    g = parent["geometry"]
    lattice = np.asarray(g["lattice_columns_angstrom"])
    n = len(g["species"])
    density = (4 * pi / 3) * 6**3 * n / abs(float(np.linalg.det(lattice)))
    graph = parent.get("ifc_graph")
    if not graph or not len(graph["center"]):
        return max(1, ceil(density))

    # The IFC archive is ordered by center. Sample whole neighborhoods, including
    # periodic self images. An IFC entry is not necessarily a TACE edge.
    centers = graph["center"]
    frac = np.asarray(g["fractional_coordinates"])
    # Keep the sample near 3,072 rows on large archives. Always take at least
    # two centers where available, and use all sites on small parents.
    count = min(n, 12, max(2, 3072 * n // len(centers)))
    edges = 0
    for k in range(count):
        i = (2 * k + 1) * n // (2 * count)
        lo, hi = bisect_left(centers, i), bisect_left(centers, i + 1)
        if hi == lo:
            continue
        delta = frac[graph["neighbor"][lo:hi]] + graph["image"][lo:hi] - frac[i]
        xyz = delta @ lattice.T
        d2 = np.einsum("ij,ij->i", xyz, xyz)
        edges += int(np.count_nonzero((d2 > 0) & (d2 < 36.0)))
    # Sparse IFCs and thin parent cells can omit periodic neighbors.
    return ceil(max(1, edges / count, 0.9 * density))


def graph_bytes(sites, edges, threshold=INTERACTION_EDGES):
    """Allocated and reserved CUDA bytes for one TACE force graph."""
    edge_kib, reserve = INTERACTIONS if edges > threshold else PRODUCTS if sites > PRODUCT_SITES else SMALL
    allocated = MODEL + (NODE_KIB * sites + edge_kib * edges) * 1024
    return allocated, ceil(allocated * reserve)


def host_bytes(sites, force_sites, edges):
    """Process RSS including graph data and the signed-force/IFC workspaces."""
    return HOST_BASE + 4096 * force_sites + 256 * edges + 1024 * sites * force_sites


def cuda_available(device, *, loaded=False):
    free, total = torch.cuda.mem_get_info(device)
    active = torch.cuda.memory_allocated(device)
    cached = torch.cuda.memory_reserved(device) - active
    # The forecast includes model weights. Avoid counting resident weights twice.
    return min(total, free + cached + (min(MODEL, active) if loaded else 0))


@lru_cache(maxsize=1)
def _cgroups():
    """Include ancestor limits, also when the v2 mount is namespaced."""
    root = Path("/sys/fs/cgroup")
    try:
        path = next(s[3:] for s in Path("/proc/self/cgroup").read_text().splitlines() if s.startswith("0::"))
    except (OSError, StopIteration):
        return ()
    leaf = root / path.lstrip("/")
    return tuple(
        p
        for p in (leaf, *leaf.parents)
        if (p == root or root in p.parents) and (p / "memory.current").exists()
    )


def host_available():
    """Remaining RAM, excluding swap. Respect cgroup high and hard limits."""
    try:
        with open("/proc/meminfo") as f:
            free = next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    if limit != resource.RLIM_INFINITY:
        try:
            pages = int(Path("/proc/self/statm").read_text().split()[0])
            free = min(free, limit - pages * os.sysconf("SC_PAGE_SIZE"))
        except OSError:
            pass
    for folder in _cgroups():
        try:
            current = int((folder / "memory.current").read_text())
            for key in ("memory.max", "memory.high"):
                value = (folder / key).read_text().strip()
                if value != "max":
                    free = min(free, int(value) - current)
        except OSError:
            continue
    return max(0, free)


def snapshot(device, degree, *, loaded=False):
    """Take one snapshot per planning decision, outside the candidate loop."""
    cuda = device.type == "cuda"
    return dict(
        neighbors=degree,
        available_vram_bytes=cuda_available(device, loaded=loaded) if cuda else None,
        available_ram_bytes=host_available(),
        host_baseline_bytes=HOST_BASE if cuda and not loaded else 0,
    )


def _cuda_atoms(degree, limit, step):
    """Stop at the first regime with an unsafe multiple of the force-cell step."""
    last = INTERACTION_EDGES // degree
    for end, (per_edge, reserve) in (
        (min(PRODUCT_SITES, last), SMALL),
        (last, PRODUCTS),
        (None, INTERACTIONS),
    ):
        atoms = max(0, int(limit / reserve) - MODEL) // ((NODE_KIB + per_edge * degree) * 1024)
        # Checkpointing can lower the peak at the next boundary. Cross it
        # only if every reachable graph up to this boundary already fits.
        if end is None or atoms // step < end // step:
            return atoms


def capacity(resources, fraction, factors, *, parent_sites):
    """Invert the quadratic host and piecewise linear CUDA bounds in constant time."""
    degree = resources["neighbors"]
    available = resources["available_vram_bytes"]
    ram = int(resources["available_ram_bytes"] * RAM_FRACTION) - resources["host_baseline_bytes"]
    # 1024*s² + (4096 + 256*d)*s <= ram/max(factors)
    b = 4096 + 256 * degree
    largest = max(factors)
    ram_sites = (isqrt(b * b + 4096 * (max(0, ram) // largest)) - b) // 2048
    if available is None:
        return ram_sites, "RAM"
    limit = int(available * fraction)
    if parent_sites is None:
        # The original v1.4 planner required every intermediate atom count to fit.
        gpu_sites = _cuda_atoms(degree, limit, 1) // largest
    else:
        gpu_sites = min(_cuda_atoms(degree, limit, parent_sites * k) // k for k in factors)
    if gpu_sites < ram_sites:
        return gpu_sites, "VRAM"
    return ram_sites, "RAM"
