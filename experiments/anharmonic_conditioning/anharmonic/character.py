"""Translation overlap at the worst supplementary point of flagged final endpoints."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save

from .analysis import write_csv
from .sensitivity import assess, reconstruct

MULTIPLET_THZ = 1.0e-6


def translation_power(masses, frequencies, eigenvectors):
    """Mean projected power of a lowest multiplet, invariant to column gauge."""
    m = np.asarray(masses)
    lowest = min(frequencies)
    vectors = eigenvectors[:, frequencies <= lowest + MULTIPLET_THZ]
    rank = vectors.shape[1]
    if not rank or not np.isfinite(m).all() or not np.all(m > 0):
        raise ValueError("Invalid masses or lowest mode")
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(rank), atol=1.0e-7)
    basis = (np.sqrt(m / m.sum())[:, None, None] * np.eye(3)).reshape(-1, 3)
    return float(np.sum(abs(basis.T @ vectors) ** 2) / rank), rank


def check(root, row, cache):
    start = time.monotonic()
    seed, rep = int(row["seed"]), int(row["rep"])
    folder = root / row["arm"] / f"s{seed}" / row["parent"]
    record = assess(folder, rep, cache)
    if (
        record["cache_sha256"] != row["cache_sha256"]
        or record["geometry"] != row["geometry"]
        or record["lowest"] != float(row["lowest"])
        or not record["negative_either"]
    ):
        raise ValueError("Different off-grid result or nonnegative minimum")
    worst = min((3, 4), key=lambda k: record[f"fc{k}_minimum_thz"])
    q = record[f"fc{worst}_q"]
    if not any(q):
        raise ValueError("Expected nonzero off-grid wavevector")
    data = folder / "evaluation" / str(rep)
    geometry = load(data / "relaxed.json")["geometry"]
    cells = load(data / "verification.json")["cells"]
    values = {}
    for cell in cells:
        k = cell["force_cell"]
        ph, _ = reconstruct(data, geometry, cell)
        solution = ph.run_qpoints([q], with_eigenvectors=True)
        frequency = solution.frequencies[0]
        t, multiplicity = translation_power(ph.primitive.masses, frequency, solution.eigenvectors[0])
        f = float(min(frequency))
        if not np.isfinite(f) or f < record[f"fc{k}_minimum_thz"] - 2.0e-5:
            raise ValueError("The point was not represented in the original audit")
        values.update({f"fc{k}_thz": f, f"fc{k}_translation": t, f"fc{k}_multiplicity": multiplicity})
    if abs(values[f"fc{worst}_thz"] - record["lowest"]) > 2.0e-5:
        raise ValueError("Off-grid worst frequency did not reproduce")
    return dict(
        arm=row["arm"],
        parent=row["parent"],
        seed=seed,
        rep=rep,
        geometry=row["geometry"],
        q=q,
        worst_cell=worst,
        lowest_thz=record["lowest"],
        translation=values[f"fc{worst}_translation"],
        both_here=max(values[f"fc{k}_thz"] for k in (3, 4)) < 0,
        **values,
        seconds=time.monotonic() - start,
    )


def run(root, report, cache):
    totals = load(report / "offgrid.json")["all_budgets"]["totals"]
    with (report / "offgrid.csv").open() as f:
        rows = [check(root, r, cache) for r in csv.DictReader(f) if float(r["lowest"]) < 0]
    result = {}
    for arm in totals:
        group = [r for r in rows if r["arm"] == arm]
        vals = [r["translation"] for r in group]
        if len(group) != totals[arm]["negative_either"]:
            raise ValueError("Missing audit record")
        result[arm] = dict(
            flagged=len(group),
            worst_thz=min((r["lowest_thz"] for r in group), default=None),
            both_here=sum(r["both_here"] for r in group),
            translation_quantiles=np.percentile(vals, [0, 50, 100]).tolist() if vals else None,
            seconds=sum(r["seconds"] for r in group),
        )
    write_csv(report / "character.csv", rows)
    save(report / "character.json", dict(multiplet_thz=MULTIPLET_THZ, additional_calls=0, methods=result))
    print(report, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/labeled"))
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("results/offgrid"))
    args = p.parse_args()
    run(args.root, args.report, args.cache)
