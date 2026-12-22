"""Compare production qualification on the same saved forces, without measurement caches."""

import argparse
import importlib.util
import json
import shutil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pusher import physics
from pusher.artifacts import load, save
from pusher.reduction import verification_record
from pusher.replay import replay


def baseline(root):
    """Load the matched physics, mesh and force archive readers from a trusted v1.3 checkout."""

    def module(name):
        spec = importlib.util.spec_from_file_location(f"pusher.old_{name}", root / "pusher" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    old = module("physics")
    old.dense = module("mesh")
    old.fd = module("force_constants")
    if old.POLICY != physics.POLICY:
        raise ValueError("Baseline and candidate protocols differ")
    return old


def run(source, code, *, check=False, adaptive=False):
    parent = (source / "screen.json").is_file()
    role = "parent" if parent else "target"
    rec = verification_record(source)
    solve = code.dense._dense_grid
    times = []

    def timed_grid(*args, **kwargs):
        start = perf_counter()
        result = solve(*args, **kwargs)
        times.append(perf_counter() - start)
        return result

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for size in code.POLICY["force_cells"]:
            name = f"fc{size}"
            (work / name).mkdir()
            for file in ("raw.npz", "baseline.npz"):
                shutil.copyfile(source / name / file, work / name / file)
        with patch.object(code.dense, "_dense_grid", timed_grid):
            start = perf_counter()
            # The mesh-only benchmark requires identical force cells in both arms.
            kwargs = {"adaptive": adaptive} if code is physics else {}
            result = code.qualify(rec, None, work, role, **kwargs)
            elapsed = perf_counter() - start
        expected = 1 if result.get("skipped_force_cells") else 2
        if len(times) != expected * (1 if code is physics else 2):
            raise ValueError(f"Unexpected number of dense transforms for {source}")
        if check:
            for file in ("relaxed.json", "reduction.json"):
                if (source / file).is_file():
                    shutil.copyfile(source / file, work / file)
            save(work / ("screen.json" if parent else "verification.json"), result)
            direct = replay(work, parent=parent, quarantine=adaptive)
        else:
            direct = None
    return result, {"mesh": sum(times), "qualify": elapsed}, direct


def compare(old, new):
    """Full receipts must match exactly. Half-grid FFT roundoff can change tied extrema."""
    if (old["decision"], old["reason"]) != (new["decision"], new["reason"]):
        raise ValueError("Changed qualification")
    return compare_cells(old["cells"], new["cells"])


def compare_cells(before, after):
    """Compare measurements on the common force lattices, in registered order."""
    errors = []
    changed_locations = 0
    for a, b in zip(before, after, strict=True):
        if {k: v for k, v in a.items() if k not in ("seconds", "half_mesh")} != {
            k: v for k, v in b.items() if k not in ("seconds", "half_mesh")
        }:
            raise ValueError("Changed fine mesh or force evidence")
        x, y = a["half_mesh"].copy(), b["half_mesh"].copy()
        for level in (x, y):
            level.pop("all_signed_frequencies_sha256")
        changed_locations += x["minimum_q_fractional"] != y["minimum_q_fractional"]
        for key in ("minimum_q_address", "minimum_q_offset", "minimum_q_fractional", "minimum_branch"):
            x.pop(key, None)
            y.pop(key, None)
        f, g = x.pop("minimum_frequency_thz"), y.pop("minimum_frequency_thz")
        if x != y or (f < 0) != (g < 0) or not abs(f - g) < 1e-9:
            raise ValueError("Changed half mesh statistics or minimum")
        errors.append(abs(f - g))
    return {"max_delta_thz": max(errors), "changed_half_q": changed_locations}


def validate(source, old):
    """Use the untimed warmup to compare every signed coarse frequency before Γ masking."""
    coarse = physics.POLICY["meshes"][0]
    original = []
    embedded = []
    frequencies = old.dense._frequencies
    summarize = physics.dense._summarize

    def capture_original(squared, factor):
        freq = frequencies(squared, factor)
        if freq.ndim == 3 and freq.shape[1] == coarse:
            original.append(freq.reshape(-1, freq.shape[-1]).copy())
        return freq

    def capture_embedded(batches, grid, *args):
        if grid[0] == coarse:
            embedded.append(batches.reshape(-1, batches.shape[-1]).copy())
        return summarize(batches, grid, *args)

    with patch.object(old.dense, "_frequencies", capture_original):
        before, _, reference = run(source, old, check=True)
    with patch.object(physics.dense, "_summarize", capture_embedded):
        after, _, direct = run(source, physics, check=True)
    validation = compare(before, after)
    x, y = np.concatenate(original), np.concatenate(embedded)
    np.testing.assert_allclose(x, y, atol=2e-5, rtol=0)
    np.testing.assert_array_equal(
        x < physics.POLICY["frequency_floor_thz"], y < physics.POLICY["frequency_floor_thz"]
    )
    validation.update(
        signed_modes=x.size,
        max_band_delta_thz=float(np.abs(x - y).max()),
        baseline_replay=reference,
        replay=direct,
    )
    evidence = load(source / ("screen.json" if (source / "screen.json").exists() else "verification.json"))
    if (after["decision"], after["reason"]) != (evidence["decision"], evidence["reason"]):
        raise ValueError("Archived decision mismatch")
    return before, validation


def benchmark(source, old, repeats):
    before, validation = validate(source, old)
    row = {"source": str(source), "decision": before["decision"], "reason": before["reason"], **validation}
    if not repeats:
        return row
    samples = {"baseline": [], "embedded": []}
    arms = [("baseline", old), ("embedded", physics)]
    for _ in range(repeats):
        for name, code in arms:
            result, times, _ = run(source, code)
            compare(before, result)
            samples[name].append(times)
        arms.reverse()
    medians = {
        name: {k: median(t[k] for t in rows) for k in ("mesh", "qualify")} for name, rows in samples.items()
    }
    return {**row, "median_seconds": medians, "samples_seconds": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path, help="Trusted v1.3 source tree")
    parser.add_argument(
        "--repeats", type=int, default=4, help="Timed pairs per case, or 0 for validation only"
    )
    parser.add_argument("folders", nargs="+", type=Path, help="Parent or target directories with fc3 and fc4")
    args = parser.parse_args()
    if args.repeats < 0:
        parser.error("--repeats must be nonnegative")
    reference = baseline(args.baseline)
    for folder in args.folders:
        print(json.dumps(benchmark(folder, reference, args.repeats)), flush=True)
