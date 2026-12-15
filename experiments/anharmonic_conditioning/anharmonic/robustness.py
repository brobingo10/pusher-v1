"""Aggregate independent training runs and compare inference-time ablations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save, sha

from .analysis import write_csv
from .score import summary


def average(parts):
    """For each target, average scores over *fits*, without pooling Monte Carlo draws."""
    first = parts[0]
    rows = []
    for sample in zip(*(item["rows"] for item in parts), strict=True):
        base = sample[0]
        identity = {k: v for k, v in base.items() if k != "metrics"}
        if any({k: v for k, v in r.items() if k != "metrics"} != identity for r in sample):
            raise ValueError("Mismatched coefficient targets or views")
        common = set.intersection(*(set(r["metrics"]) for r in sample))
        methods = {}
        for m in sorted(common):
            keys = base["metrics"][m].keys()
            if any(r["metrics"][m].keys() != keys for r in sample):
                raise ValueError("Inconsistent defined directions")
            methods[m] = {k: float(np.mean([r["metrics"][m][k] for r in sample])) for k in keys}
        rows.append(dict(**identity, metrics=methods))
    if any(item[k] != first[k] for k in ("view", "data", "cache_sha256", "draws", "seed") for item in parts):
        raise ValueError("Not a paired score ensemble")
    return rows


def flatten(dest, view, fit, reference, methods):
    for model, scores in methods.items():
        for key, rec in scores.items():
            if rec is not None:
                low, high = rec["interval"]
                dest.append(
                    dict(
                        view=view,
                        training_seed=fit,
                        baseline=reference,
                        variant=model,
                        metric=key,
                        parents=rec["n"],
                        before=rec["baseline"],
                        after=rec["conditioned"],
                        change=rec["delta"],
                        lo=low,
                        hi=high,
                    )
                )


def run(folder, seeds):
    report, csv = {}, []
    for view in ("scheduled", "archive"):
        paths = [folder / f"{view}-s{s}.json" for s in seeds]
        parts = [load(p) for p in paths]
        if [p["training_seed"] for p in parts] != seeds or not parts[0]["v1_max_abs"]:
            raise ValueError("Expected the production fit first")
        for p in parts:
            flatten(csv, view, p["training_seed"], "masked", p["summary"]["methods"])
        mean = average(parts)
        agg = summary(mean)
        flatten(csv, view, "average", "masked", agg["methods"])
        nonzero = [r for r in mean if r["target_l2"] > 1.0e-6]
        nonzero_score = summary(nonzero)["methods"]["scaled_vector"]
        tests = []
        for source, left, right in (
            ("average", "scaled", "scaled_vector"),
            ("average", "zeroed", "scaled_vector"),
            ("average", "axes_off", "scaled_vector"),
            ("average", "scaled_mix", "scaled_vector"),
            (13, "estimated", "scalar"),
        ):
            sample = mean if source == "average" else parts[0]["rows"]
            scores = summary(sample, reference=left)["methods"][right]
            tests.append(dict(fit=source, baseline=left, variant=right, scores=scores))
            flatten(csv, view, source, left, {right: scores})
        report[view] = dict(
            training_seeds=seeds,
            files=[sha(p) for p in paths],
            v1_max_abs=parts[0]["v1_max_abs"],
            mean=agg,
            nonzero_target=nonzero_score,
            ablations=tests,
        )
        print(view)
        for k in (
            "amplitude",
            "signed",
            "rms",
            "bounded_rms",
            "both_capped_rms",
            "direction",
            "axis",
            "composition",
        ):
            rec = agg["methods"]["scaled_vector"][k]
            print(k, round(rec["delta"], 6), [round(x, 6) for x in rec["interval"]])
    save(folder / "aggregate.json", report)
    write_csv(folder / "scores.csv", csv)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("reports/coefficients"))
    p.add_argument("--seeds", type=int, nargs="+", default=[13, 17, 29])
    args = p.parse_args()
    run(args.folder, args.seeds)
