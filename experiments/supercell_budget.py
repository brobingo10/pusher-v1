"""Paired LowK budget benchmark. Run one policy per fresh Linux process."""

import argparse
import gc
import json
import resource
import time
from pathlib import Path

import torch

from pusher.artifacts import load, save, sha
from pusher.physics import atoms
from pusher.pipeline import run_parent
from pusher.runtime import Config, Session
from pusher.sampling import sample
from pusher.validation import parent_seed
from pusher_model.budget import VRAM_FRACTION, parse_sites
from pusher_selector.dataset import Release
from pusher_selector.sample import screened_parent


def sources(args):
    if args.snapshot:
        release = Release(args.snapshot, "validation")
        for pid, entry in sorted(release.ledger.items()):
            if entry.get("screen_reason") == "stationary_saddle":
                path = release.folder(pid)
                if sha(path / "screen.json") != entry["screen_sha256"]:
                    raise ValueError(f"Changed validation parent {pid}")
                yield path
    yield from args.parents


def measure(session, folder, out, physical):
    cfg = session.config
    pid = folder.name
    seed = parent_seed(cfg.seed, pid)
    gc.collect()
    if physical:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    cpu = time.process_time()
    start = time.perf_counter()
    if physical:
        report = run_parent(folder, out / pid, session, seed=seed)
        torch.cuda.synchronize()
    else:
        parent, cat, _ = screened_parent(folder)
        budget = session.budget(parent)
        draws, reason = sample(session, parent, cat, seed, budget=budget)
    elapsed = time.perf_counter() - start
    row = dict(
        parent=pid,
        seed=seed,
        policy=cfg.max_sites,
        wall_s=round(elapsed, 4),
        cpu_s=round(time.process_time() - cpu, 4),
        rss_high_water_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if physical:
        row.update(
            cuda_peak_bytes=torch.cuda.max_memory_allocated(),
            cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            **report["counts"],
            report_sha256=sha(out / pid / "report.json"),
        )
        batch = load(out / pid / "draws.json")
        budget, draws, reason = batch["supercell_budget"], batch["draws"], batch["reason"]
    row.update(
        **budget,
        screen_sha256=sha(folder / "screen.json"),
        reason=reason,
        proposed=len(draws),
        sites=[d["sites"] for d in draws],
        distinct_cells=len({str(d["selection"]["generation_matrix"]) for d in draws}),
    )
    if any(n > budget["max_sites"] for n in row["sites"]):
        raise ValueError("Proposal beyond declared budget")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", nargs="*", type=Path, help="screened directories, named by parent ID")
    parser.add_argument("--snapshot", type=Path, help="include all validation saddles in a local v1 release")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-sites", type=parse_sites, required=True)
    parser.add_argument("--parent-copies", type=int)
    parser.add_argument("--max-force-sites", type=int)
    parser.add_argument("--vram-fraction", type=float, default=VRAM_FRACTION)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--physical", action="store_true", help="CUDA relaxation and full verification")
    args = parser.parse_args()
    paths = list(sources(args))
    if not paths or len({p.name for p in paths}) != len(paths):
        parser.error("supply a nonempty panel with distinct parent IDs")
    cfg = Config(
        device="cuda" if args.physical else "cpu",
        offline=True,
        max_sites=args.max_sites,
        parent_copies=args.parent_copies,
        max_force_sites=args.max_force_sites,
        vram_fraction=args.vram_fraction,
        samples=args.samples,
        seed=args.seed,
    )
    session = Session(cfg)
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "settings.json",
        dict(
            **session.identity, study_seed=cfg.seed, physical=args.physical, parents=[p.name for p in paths]
        ),
    )
    if args.physical:
        # Pay model loading and kernel compilation once before the first timer.
        parent, _, _ = screened_parent(paths[0])
        atoms(parent["geometry"], session.calc).get_forces()
        session.calc.reset()
    with (args.out / "measurements.jsonl").open("x") as stream:
        for path in paths:
            row = measure(session, path, args.out, args.physical)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(path.name, row["sites"], row.get("strict"), row["wall_s"], flush=True)


if __name__ == "__main__":
    main()
