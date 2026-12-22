"""Measure actual 4³ force calls at increasing generation sizes on HoGa₂."""

import gc
import json
import resource
import time
from pathlib import Path

import torch
from ase.io import read

from pusher.budget import check_force_size
from pusher.physics import POLICY
from pusher.runtime import Config, Session

REPEATS = [(1, 1, 1), (2, 2, 1), (2, 2, 2), (4, 2, 2), (4, 3, 2), (4, 4, 2), (4, 3, 3)]


def measure(parent, repeats):
    cfg = Config(device="cuda", offline=True)
    calc = Session(cfg).calc
    parent.calc = calc
    parent.get_forces()
    edges = []
    calc.model.register_forward_pre_hook(lambda model, inputs: edges.append(inputs[0].edge_index.size(1)))
    for repeat in repeats:
        cell = parent.repeat(repeat)
        check_force_size(len(cell), cfg.max_force_sites)
        system = cell.repeat((max(POLICY["force_cells"]),) * 3)
        system.positions[0, 0] += POLICY["displacement_angstrom"]
        system.calc = calc
        calc.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        edges.clear()
        times = []
        for _ in range(3):
            calc.reset()
            start = time.perf_counter()
            system.get_forces()
            torch.cuda.synchronize()
            times.append(round(time.perf_counter() - start, 5))
        if len(edges) != len(times) or len(set(edges)) != 1:
            raise RuntimeError("Expected the same graph for all measured calls")
        print(
            json.dumps(
                dict(
                    sites=len(cell),
                    force_sites=len(system),
                    edges=edges[0],
                    times_s=times,
                    rss_high_water_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                    cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parent = Path(__file__).resolve().parents[1] / "examples" / "POSCAR"
    if not parent.is_file():
        raise SystemExit("Run this experiment from a Pusher source tree containing examples/POSCAR.")
    measure(read(parent), REPEATS)
