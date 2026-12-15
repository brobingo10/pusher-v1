"""Additional discoveries beyond an independent v1.0 budget of the same size.

All arithmetic is post hoc. Each experiment remains an independent set of
sealed starts, with its own within-budget representative measurements.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

from pusher.artifacts import load, save, sha
from pusher_model.release_geometry import _Geometries

from .analysis import COSTS, distinct, efficiency, write_csv
from .statistics import paired_means, weights_for_clusters


def incremental(first, second, matcher):
    """Greedy matching in acquisition order, retaining all first-budget representatives."""
    combined = distinct([*first, *second], matcher)
    if combined[: len(first)] != first:
        raise ValueError("First budget has duplicate representatives")
    return dict(
        added=len(combined) - len(first),
        combined=len(combined),
        any_added=int(len(combined) > len(first)),
        newly_solved=int(not first and bool(second)),
        covered=int(bool(combined)),
    )


def summarize(rows, arms):
    """Reweight whole formulas, keeping all orders of the same parent together."""
    ids = [r["formula"] for r in rows]
    weights = weights_for_clusters(ids)
    base, new = [[r[arm] for r in rows] for arm in arms]
    stats = {
        k: paired_means([r[k] for r in base], [r[k] for r in new], ids, weights=weights)
        for k in ("added", "combined", "any_added", "newly_solved", "covered")
    }
    # These are second-budget costs alone. A first-budget success is never
    # counted again as a discovery, but repeated measurement still costs work.
    return dict(
        methods=arms,
        parents=len({r["parent"] for r in rows}),
        formulas=len(set(ids)),
        seed_orders=sorted({(r["first"], r["second"]) for r in rows}),
        matched_rows=len(rows),
        paired=stats,
        per_added=efficiency(base, new, "added", weights),
    )


def evaluate(root, report):
    comparison = load(report / "comparison.json")
    arms, seeds = comparison["methods"], comparison["seeds"]
    if len(seeds) < 2 or comparison["prefix"] is not None or arms[0] != "v1":
        raise ValueError("Expected complete, matched replicate studies")
    groups = defaultdict(dict)
    for row in load(report / "paired.json"):
        groups[row["parent"]][row["seed"]] = row
    if len(groups) != comparison["cohort_size"]:
        raise ValueError("Incomplete comparison")
    rows, lines = [], []
    for pid, budgets in groups.items():
        if list(budgets) != seeds:
            raise ValueError("Missing replicate or changed seed order")
        matcher = _Geometries()
        for s, row in budgets.items():
            for arm in arms:
                folder = root / arm / f"s{s}" / pid
                if load(folder / "cpu.json")["report_sha256"] != sha(folder / "report.json"):
                    raise ValueError("Physical summary changed")
                daughters = load(folder / "report.json")["daughters"]
                strict = [
                    matcher.add(load(folder / d["record"])["geometry"], d["geometry_sha256"])
                    for d in daughters
                    if d["strict"]
                ]
                if strict != row["keys"][arm]["strict"]:
                    raise ValueError("Changed strict indices")
        for a, b in permutations(seeds, 2):
            first = budgets[a]["keys"]["v1"]["strict"]
            info = dict(parent=pid, formula=budgets[a]["formula"], first=a, second=b, first_strict=len(first))
            result = dict(info)
            for arm in arms:
                second = budgets[b]["keys"][arm]["strict"]
                counts = incremental(first, second, matcher)
                charges = {key: budgets[b][arm][key] for key in COSTS}
                result[arm] = dict(**counts, **charges)
                lines.append(dict(**info, arm=arm, second_strict=len(second), **counts, **charges))
            rows.append(result)
    summary = summarize(rows, arms)
    print(report, summary["paired"]["added"])
    write_csv(report / "discovery.csv", lines)
    save(report / "discovery.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("results/labeled"))
    args = p.parse_args()
    evaluate(args.root, args.report)
