"""Score matched starting fields and cap-induced error bounds on a common endpoint subset."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save, sha
from pusher.pipeline import _read_run
from pusher_model.joint_flow import JOINT_SETTINGS

from .analysis import write_csv
from .decompose import soft, soft_rms
from .mechanism import CALIBRATION
from .paths import MAX_GAP, errors, path_record, projection
from .propose import assert_matched
from .statistics import paired_means, weights_for_clusters

RMS = JOINT_SETTINGS["max_rms_angstrom"]
PEAK = JOINT_SETTINGS["max_site_angstrom"]


def limit(ray):
    """Maximum allowed RMS along a given Cartesian field."""
    if soft_rms(ray) <= 1e-12:
        raise ValueError("Expected a nonzero soft direction")
    return min(RMS, PEAK * soft_rms(ray) / np.linalg.norm(ray, axis=1).max())


def rescale(draw, gain):
    raw = (np.array(draw["coefficient_basis"]) @ draw["joint_coefficients_angstrom"]["decoded"]).reshape(
        -1, 3
    )
    cap = limit(raw)
    np.testing.assert_allclose(raw * min(1, cap / soft_rms(raw)), soft(draw), rtol=2e-6, atol=1e-7)
    return raw * min(gain, cap / soft_rms(raw))


def best_fixed_ray(start, target):
    """Separate optima for magnitude and vector distance. The target is known only for scoring."""
    power = soft_rms(target)
    unit = start / soft_rms(start)
    cap = limit(start)
    projection = (target * unit).sum() / len(start)
    best = max(0.0, min(cap, projection)) * unit
    return dict(
        rms_limit_error=max(0.0, power - RMS),
        fixed_ray_amplitude_error=max(0.0, power - cap),
        fixed_ray_vector_error=soft_rms(best - target),
        v1_ray_limit=cap,
        target_rms=power,
        over_rms_cap=float(power > RMS),
    )


def aggregate(rows, arms, ids):
    """Keep the parent and formula weights used in the original path diagnostic."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["parent"]].append(row)
    labels = list(ids.values())
    weights = weights_for_clusters(labels)

    def pair(left, right):
        def means(key):
            return [
                np.mean([r[key] for r in groups[pid] if r[key] is not None])
                if any(r[key] is not None for r in groups[pid])
                else np.nan
                for pid in ids
            ]

        return paired_means(means(left), means(right), labels, weights=weights)

    keys = ("amplitude_error", "angle", "vector_error", "start_rms")

    def versus(reference, arm):
        return {k: pair(reference + "_" + k, arm + "_" + k) for k in keys}

    return dict(
        shared_draws=len(rows),
        shared_parents=len({r["parent"] for r in rows}),
        over_rms_cap=sum(int(r["over_rms_cap"]) for r in rows),
        compared_to_v1={arm: versus("v1", arm) for arm in arms},
        primary_vs_rescaled=versus("rescaled", "pes"),
        bounds={
            k: pair(ref, k)
            for ref, k in (
                ("v1_amplitude_error", "rms_limit_error"),
                ("v1_amplitude_error", "fixed_ray_amplitude_error"),
                ("v1_vector_error", "fixed_ray_vector_error"),
                ("v1_start_rms", "target_rms"),
                ("v1_start_rms", "v1_ray_limit"),
                ("over_rms_cap", "over_rms_cap"),
            )
        },
    )


def compare(root, report, *, controls):
    old = load(report / "paths.json")
    with (report / "paths.csv").open() as f:
        index = {(r["parent"], int(r["seed"]), int(r["draw"])): r for r in csv.DictReader(f)}
    fit = load(CALIBRATION)
    if (
        old["methods"] != ["v1", "pes"]
        or len(index) != old["all_budgets"]["draws"]
        or fit["split"] != "train"
        or fit["optimum"] != fit["grid"][int(np.argmin(fit["mean"]))]
    ):
        raise ValueError("Expected the primary comparisons and training scale")
    arms = ["v1", "pes"] + controls
    ids, rows = {}, []
    for pair in load(report / "paired.json"):
        pid, seed = pair["parent"], pair["seed"]
        ids[pid] = pair["formula"]
        relevant = [i for i in range(4) if index[pid, seed, i]["shared"] == "True"]
        if not relevant:
            continue
        data = {}
        for arm in arms:
            loc = root / arm / f"s{seed}" / pid
            draws = _read_run(loc)[1]["draws"]
            if arm != "v1":
                assert_matched(draws, data["v1"][0])
            if arm in ("v1", "pes"):
                if sha(loc / "report.json") != load(loc / "cpu.json")["report_sha256"]:
                    raise ValueError("Expected replayed physical evidence")
                attempts = load(loc / "report.json")["attempts"]
            else:
                # Controls contribute only the independent, sealed starting fields.
                attempts = None
            data[arm] = (draws, loc, attempts)
        for i in relevant:
            observed = index[pid, seed, i]
            ends = []
            for arm in ("v1", "pes"):
                draws, loc, attempts = data[arm]
                _, end, mass, _ = path_record(loc, draws[i], attempts[i])
                ends.append(end)
            gap = soft_rms(ends[0] - ends[1])
            if observed["change"] != "same_strict" or gap > MAX_GAP or gap != float(observed["endpoint_gap"]):
                raise ValueError("Missing registered pair")
            v1 = data["v1"][0][i]
            target = projection(v1, np.mean(ends, axis=0), mass)
            fields = {arm: soft(data[arm][0][i]) for arm in arms}
            fields["rescaled"] = rescale(v1, fit["optimum"])
            stats = best_fixed_ray(fields["v1"], target)
            for arm, field in fields.items():
                for k, v in errors(field, target).items():
                    if k == "target_rms":
                        continue
                    if arm in ("v1", "pes"):
                        name = ("v1" if arm == "v1" else "alternative") + "_soft_" + k
                        if observed[name] and abs(float(observed[name]) - v) > 1e-8:
                            raise ValueError("Differences from original path diagnostic")
                    stats[arm + "_" + k] = v
            rows.append(dict(parent=pid, formula=ids[pid], seed=seed, draw=i, **stats))
    results = aggregate(rows, [*arms, "rescaled"], ids)
    if results["shared_draws"] != old["all_budgets"]["shared_draws"]:
        raise ValueError("Missing matched draws")
    save(
        report / "shared.json",
        dict(
            **results,
            additional_force_calls=0,
            calibration_sha256=sha(CALIBRATION),
            paths_sha256=sha(report / "paths.csv"),
            scale=fit["optimum"],
        ),
    )
    write_csv(report / "shared.csv", rows)
    print(report, "draws", len(rows), "exceeding RMS bound", results["over_rms_cap"])
    for key, value in results["compared_to_v1"].items():
        print(key, {k: round(v["conditioned"], 5) for k, v in value.items()})


if __name__ == "__main__":
    compare(Path("results/labeled"), Path("reports/labeled"), controls=["quartic", "mixed"])
    compare(Path("results/unsolved"), Path("reports/physical-unsolved"), controls=[])
