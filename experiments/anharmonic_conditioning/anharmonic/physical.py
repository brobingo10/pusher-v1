"""Run the frozen v1 physical evaluator on previously sealed starts.

Prestage the exact files its GPU operations would write. Run the mesh solves,
grouping checks, independent trajectory/phonon replay and export in CPU workers
so a single GPU can move on to the next parent. No evaluation result returns
to a proposal model.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import batched
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from pusher import force_constants as fd
from pusher.artifacts import bind, exclusive, load, save, sha
from pusher.evaluation import relax_one
from pusher.physics import POLICY, PROTOCOL, atoms
from pusher.pipeline import _evaluate, _read_run
from pusher.runtime import JOINT_SHA, Config, Session
from pusher_model.release_geometry import _Geometries

from .data import TACE, cohort, parent_order, release
from .propose import assert_matched


class Meter(Calculator):
    """Count actual TACE calls, including rebuilds and failed attempts."""

    def __init__(self, calc):
        super().__init__()
        self.delegate = calc
        self.implemented_properties = calc.implemented_properties

    @contextmanager
    def stage(self, folder, draw, label):
        self.reset()
        self.draw, self.label = draw, label
        with (folder / "calls.jsonl").open("a") as self.log:
            yield

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms)
        t0 = time.monotonic()
        ok = False
        try:
            self.delegate.calculate(atoms, properties, system_changes)
            self.results = self.delegate.results.copy()
            ok = True
        finally:
            record = dict(
                draw=self.draw, stage=self.label, sites=len(atoms), seconds=time.monotonic() - t0, success=ok
            )
            print(json.dumps(record, allow_nan=False), file=self.log, flush=True)


def representatives(attempts, matches):
    # Repeat the order in pusher.evaluation.measure. CPU evaluation below
    # independently repeats grouping and must use the exact same representatives.
    keys = []
    for row in sorted(attempts, key=lambda a: a["fmax"]):
        g = row["geometry_sha256"]
        if row["status"] == "candidate" and not any(matches.same(g, other) for other in keys):
            keys.append(g)
            yield row["draw"]


def stage_fc(loc, scale, calc):
    relaxed = load(loc / "relaxed.json")
    g = relaxed["geometry"]
    d = loc / f"fc{scale}"
    bind(
        d / "identity.json",
        dict(geometry_sha256=relaxed["geometry_sha256"], force_cell=scale, protocol=PROTOCOL),
    )
    masses = atoms(g).get_masses()
    ph = fd._phonon(g, masses, np.eye(3, dtype=int) * scale, POLICY)
    fd._site_order(g, ph)
    meter = fd._Meter(d, {})
    fd._baseline(g, masses, calc, d / "baseline.npz", meter)
    fd._signed_ifcs(ph, calc, d, POLICY["displacement_angstrom"], meter)


@contextmanager
def time_phase(folder, key, timings):
    """Include both failed and successful phases in a resumed run's elapsed time."""
    start = time.monotonic()
    try:
        yield
    finally:
        timings[key] += time.monotonic() - start
        save(folder / "stage-time.json", timings)


def prestage(folder, calc, runtime):
    with exclusive(folder):
        _, batch = _read_run(folder)
        evidence = folder / "evaluation"
        if (folder / "gpu.json").exists():
            return
        timer = folder / "stage-time.json"
        timings = load(timer) if timer.exists() else dict(relax_seconds=0.0, fc_seconds=0.0)
        with time_phase(folder, "relax_seconds", timings):
            if batch["draws"]:
                bind(
                    evidence / "inputs.json",
                    dict(receipt_sha256=sha(folder / "receipt.json"), protocol=PROTOCOL, runtime=runtime),
                )
            attempts, matches = [], _Geometries()
            for i, draw in enumerate(batch["draws"]):
                with calc.stage(folder, i, "relax"):
                    attempts.append(relax_one(evidence / str(i), draw, i, calc, matches))
        with time_phase(folder, "fc_seconds", timings):
            reps = list(representatives(attempts, matches))
            for i in reps:
                for scale in POLICY["force_cells"]:
                    with calc.stage(folder, i, f"fc{scale}"):
                        stage_fc(evidence / str(i), scale, calc)
                    torch.cuda.empty_cache()
        save(folder / "gpu.json", dict(reps=reps, runtime=runtime, **timings))


def finish(folder):
    """The stock evaluator will fail if any required TACE call is still missing."""
    torch.set_num_threads(2)
    with exclusive(folder):
        t0 = time.monotonic()
        gpu = load(folder / "gpu.json")
        report = _evaluate(folder, SimpleNamespace(calc=None, runtime=gpu["runtime"]))
        if [g["rep"] for g in report["groups"]] != gpu["reps"]:
            raise ValueError("Group assignment changed")
        elapsed = time.monotonic() - t0
        if not (folder / "cpu.json").is_file():
            save(folder / "cpu.json", dict(seconds=elapsed, report_sha256=sha(folder / "report.json")))
        return folder, elapsed


def study_folders(studies, ids=None):
    r = release("validation")
    for path in studies:
        meta = load(path / "study.json")
        if meta["data"] != r.identity or meta["parents"] != cohort(r, meta["cohort"]):
            raise ValueError("Invalid validation cohort")
        if ids and not set(ids).issubset(meta["parents"]):
            raise ValueError("ID outside this validation cohort")
        for pid in meta["parents"]:
            if ids and pid not in ids:
                continue
            folder = path / pid
            if (folder / "cpu.json").is_file():
                if sha(folder / "report.json") != load(folder / "cpu.json")["report_sha256"]:
                    raise ValueError("Changed report")
                continue
            plan, _ = _read_run(folder)
            if plan["source"]["screen_sha256"] != r.ledger[pid]["screen_sha256"]:
                raise ValueError("Invalid validation parent")
            yield folder


def paired_folders(studies, ids=None, shard=(0, 1)):
    """Interleave matched arms by parent. A resumed run preserves its ordering."""
    index, count = shard
    if len(studies) % 2 or not 0 <= index < count:
        raise ValueError("Expected pairs of baseline and conditioned paths, and a valid zero-based shard")
    todo = set(study_folders(studies, ids))
    for left, right in batched(studies, 2):
        a, b = [load(folder / "study.json") for folder in (left, right)]
        if (
            a["checkpoint_sha256"] != JOINT_SHA
            or "conditioning" not in b
            or any(
                a[k] != b[k]
                for k in (
                    "seed",
                    "parents",
                    "cohort",
                    "samples",
                    "strategy",
                    "selector_sha256",
                    "max_sites",
                    "temperature",
                    "diversity",
                )
            )
        ):
            raise ValueError("Unmatched study plans")
        order = parent_order(a["seed"], a["parents"])[index::count]
        for j, pid in enumerate(order):
            pair = (left / pid, right / pid)
            if not todo.intersection(pair):
                continue
            control, other = [_read_run(loc)[1]["draws"] for loc in pair]
            assert_matched(other, control)
            for loc in pair[::-1] if j % 2 else pair:
                if loc in todo:
                    yield loc


def evaluate(args):
    pending = []
    session = Session(Config(tace=TACE, device=args.device))
    calc = None
    folders = (
        list(paired_folders(args.studies, args.ids, args.shard))
        if args.paired
        else list(study_folders(args.studies, args.ids))
    )
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        deferred = set()
        for index, folder in enumerate(folders):
            if not (folder / "gpu.json").exists():
                if args.cpu_only:
                    continue
                if calc is None:
                    calc = Meter(session.calc)
                t0 = time.monotonic()
                print("GPU", index + 1, "/", len(folders), folder)
                try:
                    prestage(folder, calc, session.runtime)
                except torch.cuda.OutOfMemoryError:
                    if folder in deferred:
                        raise
                    # Defer once on a busy shared device. Keep every force
                    # record and retry the same sealed geometry, never redraw.
                    deferred.add(folder)
                    folders.append(folder)
                    print("GPU memory busy, deferred", folder)
                if not (folder / "gpu.json").exists():
                    calc.reset()
                    calc.delegate.reset()
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                print("Staged", folder, round(time.monotonic() - t0, 2))
                torch.cuda.empty_cache()
            pending.append(pool.submit(finish, folder))
            for task in list(pending):
                if task.done():
                    print("Replayed", task.result())
                    pending.remove(task)
        for task in pending:
            print("Replayed", task.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="+", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--paired", action="store_true", help="Supply v1 and alternative paths in pairs")
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"), default=(0, 1))
    args = parser.parse_args()
    if not args.paired and tuple(args.shard) != (0, 1):
        parser.error("--shard needs --paired")
    evaluate(args)
