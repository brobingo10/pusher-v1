"""Separate decreases and increases of soft RMS in the sealed validation starts."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from pusher.artifacts import save, sha
from pusher.pipeline import _read_run

from .analysis import write_csv
from .data import cohort, release
from .decompose import soft, soft_rms
from .propose import assert_matched
from .shared import limit

TOL = 1e-6
REPORTS = Path("reports")


def audit_root(original, alternative):
    """Solve the force quadratic independently from its two polynomial roots."""
    (record,) = alternative["quartic"]
    u = soft(original)
    rms = soft_rms(u)
    cap = limit(u)
    s, b, c = (record[k] for k in ("s", "b", "c"))
    roots = np.roots([c, b, s])
    admissible = [float(r.real) for r in roots if r.imag == 0 and 0 < r.real < cap and b + 2 * c * r.real < 0]
    radius = min(admissible, default=cap)
    np.testing.assert_allclose(
        [rms, cap, radius], [record["v1_rms"], record["cap"], record["radius"]], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(soft(alternative), u * radius / rms, rtol=2e-6, atol=1e-7)
    return "interior" if admissible else "cap"


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["change"]].append(r)
    out = {}
    for change, group in sorted(groups.items()):
        result = dict(
            draws=len(group),
            parents=len({r["parent"] for r in group}),
            interior_roots=sum(r["root"] == "interior" for r in group) if group[0]["root"] else None,
            mean_rms_v1=float(np.mean([r["rms_v1"] for r in group])),
            mean_rms_model=float(np.mean([r["rms_model"] for r in group])),
        )
        for arm in ("v1", "radius", "direction", "model"):
            energy = np.array([r[arm] for r in group])
            result[arm] = dict(
                median=float(np.median(energy)),
                below=int((energy < 0).sum()),
                deep=int((energy < -1).sum()),
            )
        out[change] = result
    return out


def changes(release_data, label, name, filename, seeds):
    path = REPORTS / filename
    with path.open() as f:
        records = list(csv.DictReader(f))
    starts = {(int(r["seed"]), r["parent"], int(r["draw"])): r for r in records}
    parents = cohort(release_data, label)
    if len(starts) != len(records) or len(starts) != 4 * len(seeds) * len(parents):
        raise ValueError("Need all paired validation draws")
    rows = []
    for seed in seeds:
        for pid in parents:
            if name == "quartic":
                a, b = [
                    _read_run(Path("results") / label / arm / f"s{seed}" / pid)[1]["draws"]
                    for arm in ("v1", name)
                ]
                assert_matched(a, b)
            for draw in range(4):
                row = starts[seed, pid, draw]
                x, y = float(row["rms_v1"]), float(row["rms_pes"])
                root = ""
                if name == "quartic":
                    root = audit_root(a[draw], b[draw])
                    np.testing.assert_allclose([x, y], [soft_rms(soft(d[draw])) for d in (a, b)], atol=1e-10)
                rows.append(
                    dict(
                        cohort=label,
                        model_name=name,
                        seed=seed,
                        parent=pid,
                        draw=draw,
                        change="unchanged" if abs(y - x) <= TOL else "smaller" if y < x else "larger",
                        root=root,
                        rms_v1=x,
                        rms_model=y,
                        model=float(row["pes"]),
                        **{k: float(row[k]) for k in ("v1", "radius", "direction")},
                    )
                )
    return rows, dict(seeds=seeds, file=filename, sha256=sha(path), groups=summarize(rows))


def main():
    data = release("validation")
    rows = []
    results = {"tolerance_angstrom": TOL, "additional_force_calls": 0}
    for label, name, filename in (
        ("labeled", "pes", "starts.csv"),
        ("labeled", "mixed", "starts-mixed-all.csv"),
        ("labeled", "quartic", "starts-quartic-all.csv"),
        ("unsolved", "pes", "starts-unsolved.csv"),
    ):
        seeds = [29, 47, 83] if label == "labeled" else [29]
        subset, report = changes(data, label, name, filename, seeds)
        results[f"{label}-{name}"] = report
        rows.extend(subset)
        for key, g in report["groups"].items():
            print(
                label,
                name,
                key,
                g["draws"],
                g["interior_roots"],
                *[(g[model]["below"], g[model]["deep"]) for model in ("v1", "radius", "direction", "model")],
            )
    write_csv(REPORTS / "radius-changes.csv", rows)
    save(REPORTS / "radius-changes.json", results)


if __name__ == "__main__":
    main()
