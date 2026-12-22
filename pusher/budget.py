"""Plan a commensurate search once. Replay uses the recorded resource snapshot."""

from pusher_model.budget import PARENT_COPIES, VRAM_FRACTION, positive, site_limit

from . import memory
from .physics import POLICY

# Reduction changes the number of displaced atoms, but preserves the original
# generation lattice in each force calculation, including non-diagonal cells.
FORCE_FACTORS = tuple(k**3 for k in POLICY["force_cells"])
FORCE_FACTOR = max(FORCE_FACTORS)
AUTO_POLICY = "whole_parent_v1"


def estimate(sites, neighbors, *, force_cell=None):
    """Unreduced force cells. The smaller lattice can have the higher CUDA peak."""
    factors = FORCE_FACTORS if force_cell is None else (force_cell**3,)
    force_sites = sites * max(factors)
    sizes = (sites * k for k in factors)
    peaks = [memory.graph_bytes(size, size * neighbors) for size in sizes if size]
    return dict(
        peak_vram_bytes=max((p[0] for p in peaks), default=0),
        reserved_vram_bytes=max((p[1] for p in peaks), default=0),
        peak_ram_bytes=memory.host_bytes(sites, force_sites, force_sites * neighbors) if sites else 0,
    )


def resolve(
    n,
    max_sites,
    parent_copies=None,
    max_force_sites=None,
    *,
    resources=None,
    vram_fraction=VRAM_FRACTION,
    policy=AUTO_POLICY,
):
    n = positive(n, "parent sites")
    if policy not in (None, AUTO_POLICY):
        raise ValueError("Unknown supercell budget policy")
    explicit = max_sites != "auto"
    # A CPU proposal has no assigned evaluation GPU. Preserve the parent target
    # in that case and recheck actual resources when evaluation starts.
    gpu = resources is not None and resources["available_vram_bytes"] is not None
    requested = None
    if explicit or parent_copies is not None or not gpu:
        requested = site_limit(n, max_sites, PARENT_COPIES if parent_copies is None else parent_copies)
    limits = {}
    if requested is not None:
        limits["request"] = requested
    if max_force_sites is not None:
        if positive(max_force_sites, "force cell sites") < FORCE_FACTOR:
            raise ValueError(
                f"Use --max-force-sites of at least {FORCE_FACTOR} for the largest force lattice"
            )
        limits["force sites"] = max_force_sites // FORCE_FACTOR
    if resources and not explicit:
        safe, reason = memory.capacity(
            resources, vram_fraction, FORCE_FACTORS, parent_sites=n if policy == AUTO_POLICY else None
        )
        limits[reason] = safe
    limiting = min(limits, key=limits.get)
    cap = limits[limiting]
    index = cap // n
    result = dict(
        parent_sites=n,
        requested_sites=requested,
        max_sites=cap,
        max_index=index,
        largest_force_cell_sites=index * n * FORCE_FACTOR,
        max_force_sites=max_force_sites,
    )
    if resources:
        result.update(
            resources=resources,
            limiting_factor=limiting,
            vram_fraction=vram_fraction,
            **estimate(index * n, resources["neighbors"]),
        )
    return result


def check_force_size(n, max_force_sites):
    if max_force_sites is not None and n * FORCE_FACTOR > max_force_sites:
        raise ValueError(
            f"The {n}-site cell needs a {n * FORCE_FACTOR}-site force calculation, "
            f"exceeding --max-force-sites {max_force_sites}. Use a smaller input or "
            "increase the limit only if memory permits."
        )


def check_memory(sites, resources, fraction, *, force_cell=None):
    """Refuse unsafe physical work without changing an explicit or recorded search."""
    peak = estimate(sites, resources["neighbors"], force_cell=force_cell)
    host = peak["peak_ram_bytes"] - memory.HOST_BASE + resources["host_baseline_bytes"]
    limits = [("RAM", host, resources["available_ram_bytes"] * memory.RAM_FRACTION)]
    if resources["available_vram_bytes"] is not None:
        limits.append(("VRAM", peak["reserved_vram_bytes"], resources["available_vram_bytes"] * fraction))
    for name, needed, limit in limits:
        if needed > limit:
            raise MemoryError(
                f"The {sites}-site cell needs an estimated {needed / 2**30:.2f} GiB {name}, "
                f"above the {limit / 2**30:.2f} GiB budget. Free memory, use a larger machine "
                "or start a smaller search."
            )
