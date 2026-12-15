"""Extra final-endpoint checks on sealed, replayed strict representatives only.

Fractional q points follow experiments/selector/OFFGRID.md from the model design
study. Reuse its 512-point Sobol design and a common lattice with denominator
256. This diagnostic has no model, calculator or effect on v1 decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save, sha
from pusher.physics import POLICY, PROTOCOL, atoms, fd, geometry_sha256
from scipy.stats import qmc

from .analysis import COSTS, efficiency, write_csv
from .statistics import paired_means, weights_for_clusters

DESIGN = "strict-endpoint-sobol-29-v1"
BLOCKS = ("sobol", "gamma", "neighbors")


def points(centers):
    """Construct disjoint point sets modulo reciprocal translations and inversion."""
    roots = np.asarray(centers, dtype=float) * 256
    if roots.shape != (2, 3) or not np.isfinite(roots).all() or np.any(roots % 8):
        raise ValueError("Expected both 32-grid extrema")
    steps = np.asarray([v for v in product((-1, 0, 1), repeat=3) if any(v)], dtype=int)

    def reduced(vectors):
        def fix(x):
            return tuple((x + 128) % 256 - 128)

        return {min(fix(v), fix(-v)) for v in vectors}

    near = reduced(d * v for d in (1, 2, 4) for v in steps)
    local = reduced(u + 4 * v for u in roots.astype(int) for v in steps) - near
    sobol = qmc.Sobol(3, scramble=True, seed=29).random_base2(9) - 0.5
    result = np.concatenate(
        (sobol, np.asarray(sorted(near)) / 256.0, np.asarray(sorted(local)).reshape(-1, 3) / 256.0)
    )
    if len(near) != 39 or np.any((np.mod(32 * result, 1) == 0).all(1)):
        raise ValueError("Probe overlaps the primary grid")
    return result, (512, len(near), len(local))


def reconstruct(directory, g, cell):
    """Reconstruct the v1 final IFCs and check the original extremum before reuse."""
    k, n = cell["force_cell"], len(g["species"])
    loc = directory / f"fc{k}"
    if (
        load(loc / "identity.json")
        != dict(geometry_sha256=geometry_sha256(g), protocol=PROTOCOL, force_cell=k)
        or sha(loc / "raw.npz") != cell["ifc_sha256"]
        or sha(loc / "baseline.npz") != cell["baseline_sha256"]
    ):
        raise ValueError("Endpoint binding changed")
    ph = fd._phonon(g, atoms(g).get_masses(), k * np.eye(3, dtype=int), POLICY)
    with np.load(loc / "raw.npz", allow_pickle=False) as a:
        f = a["signed_forces_ev_a"]
        dx = POLICY["displacement_angstrom"]
        if (
            f.shape != (n, 3, 2, n * k**3, 3)
            or not np.isfinite(f).all()
            or not np.array_equal(a["signs"], [-1, 1])
            or float(a["displacement_angstrom"]) != dx
        ):
            raise ValueError("Invalid endpoint signed forces")
        fc = (f[:, :, 0] - f[:, :, 1]) / (2 * dx)
        ph.force_constants = np.ascontiguousarray(fc.transpose(0, 2, 1, 3))
        ph.symmetrize_force_constants(level=2, show_drift=False)
        np.testing.assert_allclose(
            ph.force_constants, a["compact_fc_conditioned_ev_a2"], atol=1.0e-10, rtol=0
        )
    center = cell["minimum_q_fractional"]
    ref = ph.run_qpoints([center]).frequencies[0]
    if not any(center):
        ref = np.delete(ref, cell["gamma_translation_branches"])
    error = abs(float(ref.min()) - cell["minimum_frequency_thz"])
    if not error < 2.0e-5:
        raise ValueError("Endpoint extremum did not reproduce")
    return ph, error


def minimum(directory, g, cell, q, counts):
    ph, error = reconstruct(directory, g, cell)
    per_q = np.concatenate([ph.run_qpoints(q[i : i + 128]).frequencies.min(1) for i in range(0, len(q), 128)])
    if len(q) != len(per_q) or not np.isfinite(per_q).all():
        raise ValueError("Missing off-grid solution")
    j = int(per_q.argmin())
    regions = np.split(per_q, np.cumsum(counts)[:-1])
    return dict(
        minimum_thz=float(per_q[j]),
        q=q[j].tolist(),
        replay_error=error,
        negatives=int((per_q < 0).sum()),
        below_floor=int((per_q < POLICY["frequency_floor_thz"]).sum()),
        **{name: float(a.min()) if len(a) else None for name, a in zip(BLOCKS, regions, strict=True)},
    )


def assess(directory, rep, cache):
    start = time.monotonic()
    folder = directory / "evaluation" / str(rep)
    report = load(directory / "report.json")
    (group,) = [g for g in report["groups"] if g["rep"] == rep]
    verified = load(folder / "verification.json")
    cells = verified["cells"]
    g = load(folder / "relaxed.json")["geometry"]
    if (
        sha(directory / "report.json") != load(directory / "cpu.json")["report_sha256"]
        or sha(folder / "verification.json") != group["verification_sha256"]
        or report["protocol"] != PROTOCOL
        or not group["strict"]
        or geometry_sha256(g) != group["geometry_sha256"]
        or min(group["minima_thz"]) < 0
        or verified["decision"] != "qualified"
        or group["decision"] != "qualified"
        or not group["replay"]["full_grid"]
        or load(folder / "replay.json") != group["replay"]
        or [c["force_cell"] for c in cells] != [3, 4]
        or [level["minimum_frequency_thz"] for c in cells for level in (c["half_mesh"], c)]
        != group["minima_thz"]
    ):
        raise ValueError("Sensitivity analysis accepts only replayed strict endpoints")
    q, counts = points([c["minimum_q_fractional"] for c in cells])
    digest = hashlib.sha256(q.astype("<f8").tobytes()).hexdigest()
    identity = dict(
        design=DESIGN,
        geometry=group["geometry_sha256"],
        q_sha256=digest,
        proof_sha256=group["verification_sha256"],
        protocol=PROTOCOL,
        cells=[c["ifc_sha256"] for c in cells],
    )
    key = hashlib.sha256((DESIGN + digest + identity["proof_sha256"]).encode()).hexdigest()
    path = cache / f"{key}.json"
    if not path.exists():
        values = [minimum(folder, g, c, q, counts) for c in cells]
        save(
            path,
            dict(
                identity=identity,
                count=len(q),
                blocks=list(counts),
                cells=values,
                seconds=time.monotonic() - start,
            ),
        )
    record = load(path)
    if record["identity"] != identity or record["count"] != len(q):
        raise ValueError("Changed audit cache")
    values = record["cells"]
    low, high = sorted(w["minimum_thz"] for w in values)
    return dict(
        cache_sha256=sha(path),
        geometry=identity["geometry"],
        points=len(q),
        original=min(group["minima_thz"]),
        lowest=low,
        negative_either=low < 0,
        negative_both=high < 0,
        below_floor=low < POLICY["frequency_floor_thz"],
        timed_seconds=record["seconds"],
        **{f"fc{k}_{s}": v for k, x in zip((3, 4), values, strict=True) for s, v in x.items()},
    )


def summarize(rows, arms, results):
    records = []
    for row in rows:
        pair = dict(parent=row["parent"], seed=row["seed"], formula=row["formula"], costs={})
        for arm in arms:
            reps = [v for k, v in results.items() if k[:3] == (row["parent"], row["seed"], arm)]
            if len(reps) != row[arm]["strict"]:
                raise ValueError("Omitted strict endpoint")
            pair[arm] = dict(
                strict=len(reps),
                negative_either=sum(r["negative_either"] for r in reps),
                negative_both=sum(r["negative_both"] for r in reps),
                below_floor=sum(r["below_floor"] for r in reps),
                retained=sum(not r["negative_either"] for r in reps),
                covered=int(any(not r["negative_either"] for r in reps)),
                irregular=sum(min(r["fc3_sobol"], r["fc4_sobol"]) < 0 for r in reps),
                near_gamma=sum(min(r["fc3_gamma"], r["fc4_gamma"]) < 0 for r in reps),
                near_extremum=sum(
                    any(r[k] is not None and r[k] < 0 for k in ("fc3_neighbors", "fc4_neighbors"))
                    for r in reps
                ),
                seconds=sum(r["timed_seconds"] for r in reps),
            )
            pair["costs"][arm] = dict(retained=pair[arm]["retained"], **{key: row[arm][key] for key in COSTS})
        records.append(pair)

    def report(group):
        clusters = [r["formula"] for r in group]
        weights = weights_for_clusters(clusters)
        totals = {}
        for arm in arms:
            t = Counter()
            for row in group:
                t.update(row[arm])
            totals[arm] = dict(t)
        diff = paired_means(*[[r[a]["retained"] for r in group] for a in arms], clusters, weights=weights)
        exposure = efficiency(*[[r["costs"][a] for r in group] for a in arms], "retained", weights)
        return dict(
            totals=totals,
            paired_retained=diff,
            per_retained={
                key: exposure[key] for key in ("precheck_calls", "precheck_atoms", "calls", "atom_calls")
            },
        )

    return dict(
        design=DESIGN,
        additional_force_calls=0,
        all_budgets=report(records),
        per_seed={
            s: report([r for r in records if r["seed"] == s]) for s in sorted({r["seed"] for r in records})
        },
    )


def run(args):
    arms = load(args.report / "comparison.json")["methods"]
    rows = load(args.report / "paired.json")
    data, jobs = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        for row in rows:
            for arm in arms:
                pid, s = row["parent"], row["seed"]
                folder = args.root / arm / f"s{s}" / pid
                proof = load(folder / "report.json")
                groups = [g for g in proof["groups"] if g["strict"]]
                if [g["geometry_sha256"] for g in groups] != row["keys"][arm]["strict"]:
                    raise ValueError("Strict representatives changed")
                for group in groups:
                    rep = group["rep"]
                    jobs[pid, s, arm, rep] = pool.submit(assess, folder, rep, args.cache)
        results = {k: job.result() for k, job in jobs.items()}
    for (pid, s, arm, rep), result in results.items():
        data.append(dict(parent=pid, seed=s, arm=arm, rep=rep, **result))
    write_csv(args.report / "offgrid.csv", data)
    report = summarize(rows, arms, results)
    save(args.report / "offgrid.json", report)
    print(report["all_budgets"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("results/labeled"))
    p.add_argument("--cache", type=Path, default=Path("results/offgrid"))
    p.add_argument("--workers", type=int, default=3)
    run(p.parse_args())
