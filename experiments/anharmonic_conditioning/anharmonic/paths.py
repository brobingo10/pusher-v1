"""Post-replay motion and direction relative to site-aligned shared strict endpoints."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save, sha
from pusher.pipeline import _read_run

from .analysis import write_csv
from .decompose import soft, soft_rms
from .propose import assert_matched
from .statistics import paired_means, weights_for_clusters

MAX_GAP = 0.02
MIN_RMS = 1.0e-6


def centered(x, mass):
    return x - np.average(x, axis=-2, weights=mass)[..., None, :]


def path_record(folder, draw, attempt):
    d = folder / "evaluation" / str(attempt["draw"])
    relaxed = load(d / "relaxed.json")
    if sha(d / "relaxed.json") != attempt["relaxed_sha256"]:
        raise ValueError("Changed final geometry")
    mass = np.asarray(relaxed["masses_amu"])
    with np.load(d / "trajectory.npz", allow_pickle=False) as data:
        pos = data["positions_angstrom"]
        f = data["forces_ev_a"]
    if (
        len(pos) != 1 + attempt["steps"]
        or f.shape != pos.shape
        or not all(np.isfinite(x).all() for x in (pos, f))
    ):
        raise ValueError("Incomplete BFGS data")
    # Pusher wraps the start and the exported endpoint. ASE records an
    # unwrapped Cartesian trajectory in the fixed generation lattice.
    start = np.asarray(draw["final_cartesian_angstrom"])
    end = start + (pos[-1] - pos[0])
    parent = draw["parent"]
    origin = np.asarray(parent["fractional_coordinates"])
    lattice = np.asarray(parent["lattice_columns_angstrom"])
    for delta, ref, x in ((start, draw["geometry"], pos[0]), (end, relaxed["geometry"], pos[-1])):
        expected = np.asarray(ref["fractional_coordinates"])
        computed = origin + np.linalg.solve(lattice, delta.T).T
        for df in (computed - expected, np.linalg.solve(lattice, x.T).T - expected):
            if np.abs(df - np.rint(df)).max() > 2.0e-6:
                raise ValueError("Trajectory, generated field and endpoint disagree")
    step = centered(np.diff(pos, axis=0), mass)
    movement = float(np.sqrt((step**2).sum((1, 2)) / len(mass)).sum())
    start, end = centered(start, mass), centered(end, mass)
    stats = dict(
        steps=attempt["steps"],
        motion=movement,
        net_motion=float(soft_rms(end - start)),
        initial_fmax=float(np.linalg.norm(f[0], axis=1).max()),
        initial_force_rms=float(soft_rms(f[0])),
    )
    return start, end, mass, stats


def projection(draw, target, mass):
    basis = np.asarray(draw["coefficient_basis"])
    d = np.repeat(np.sqrt(mass), 3)
    coeff = np.linalg.pinv(d[:, None] * basis, rcond=1.0e-10) @ (d * target.ravel())
    return (basis @ coeff).reshape(target.shape)


def errors(start, target):
    x, y = soft_rms(start), soft_rms(target)
    angle = None
    if min(x, y) > MIN_RMS:
        cos = (start * target).sum() / len(target) / x / y
        angle = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return dict(
        start_rms=float(x),
        target_rms=float(y),
        amplitude_error=float(abs(x - y)),
        angle=angle,
        vector_error=float(soft_rms(start - target)),
    )


def compare(folders, draws, attempts, matched):
    data = [path_record(loc, draw, a) for loc, draw, a in zip(folders, draws, attempts, strict=True)]
    (x, a, m, v1), (y, b, other, new) = data
    np.testing.assert_array_equal(m, other)
    gap = float(soft_rms(a - b))
    shared = matched and gap <= MAX_GAP
    ref = (a + b) * 0.5
    proj = projection(draws[0], ref, m)
    for stats, draw, field in zip((v1, new), draws, (x, y), strict=True):
        for name, pred, target in (("full", field, ref), ("soft", soft(draw), proj)):
            stats.update(
                {name + "_" + key: val if shared else None for key, val in errors(pred, target).items()}
            )
    return dict(
        endpoint_gap=gap,
        shared=shared,
        **{"v1_" + k: v for k, v in v1.items()},
        **{"alternative_" + k: v for k, v in new.items()},
    )


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["parent"]].append(row)
    ids = [family[0]["formula"] for family in groups.values()]
    w = weights_for_clusters(ids)

    def mean(family, key):
        x = [r[key] for r in family if r[key] is not None]
        return np.mean(x) if x else np.nan

    stats = {}
    for key in rows[0] if rows else []:
        if key.startswith("v1_"):
            name = key.removeprefix("v1_")
            stats[name] = paired_means(
                [mean(family, key) for family in groups.values()],
                [mean(family, "alternative_" + name) for family in groups.values()],
                ids,
                weights=w,
            )
    return dict(
        draws=len(rows),
        parents=len(groups),
        shared_draws=sum(r["shared"] for r in rows),
        shared_parents=sum(any(r["shared"] for r in family) for family in groups.values()),
        metrics=stats,
    )


def run(args):
    plan = load(args.report / "comparison.json")
    methods = plan["methods"]
    with (args.report / "transitions.csv").open() as f:
        transitions = {(r["parent"], int(r["seed"]), int(r["draw"])): r["change"] for r in csv.DictReader(f)}
    rows = []
    for record in load(args.report / "paired.json"):
        pid, s = record["parent"], record["seed"]
        folders = [args.root / arm / f"s{s}" / pid for arm in methods]
        pairs = []
        for loc in folders:
            if load(loc / "cpu.json")["report_sha256"] != sha(loc / "report.json"):
                raise ValueError("Expected completed replay")
            pairs.append((_read_run(loc)[1]["draws"], load(loc / "report.json")["attempts"]))
        (a, aa), (b, bb) = pairs
        assert_matched(a, b)
        for i, (x, y, left, right) in enumerate(zip(a, b, aa, bb, strict=True)):
            change = transitions[pid, s, i]
            outcome = compare(folders, (x, y), (left, right), change == "same_strict")
            rows.append(dict(parent=pid, formula=record["formula"], seed=s, draw=i, change=change, **outcome))
    if len(rows) != len(transitions):
        raise ValueError("Inconsistent number of attempts")
    result = dict(
        methods=methods,
        alignment_rms=MAX_GAP,
        minimum_direction_rms=MIN_RMS,
        all_budgets=aggregate(rows),
        per_seed={s: aggregate([r for r in rows if r["seed"] == s]) for s in plan["seeds"]},
    )
    write_csv(args.report / "paths.csv", rows)
    save(args.report / "paths.json", result)
    print(args.report, result["all_budgets"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/labeled"))
    p.add_argument("--report", type=Path, required=True)
    run(p.parse_args())
