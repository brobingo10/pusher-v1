"""Time a single shared raw-parent screen for the supercell benchmark."""

import argparse
import resource
import time
from pathlib import Path

import torch

from pusher.artifacts import save, sha
from pusher.budget import check_force_size
from pusher.physics import screen_parent
from pusher.runtime import Config, Session
from pusher.structures import read_crystal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = Config(device="cuda", offline=True)
    g = read_crystal(args.input)
    n = len(g["species"])
    check_force_size(n, cfg.max_force_sites)
    args.out.mkdir(parents=True, exist_ok=False)
    calc = Session(cfg).calc
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    screen = screen_parent(g, calc, args.out)
    torch.cuda.synchronize()
    record = dict(
        input_sha256=sha(args.input),
        decision=screen["decision"],
        reason=screen["reason"],
        sites=n,
        time=time.perf_counter() - start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    save(args.out / "screen-cost.json", record)
    print(record)


if __name__ == "__main__":
    main()
