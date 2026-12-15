"""Validate matched starts and aggregate Monte Carlo and deployment diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save
from pusher.pipeline import _read_run

from .analysis import check_study, write_csv
from .cost import probe_cost
from .data import cohort, release
from .decompose import ARMS, soft, soft_rms
from .propose import assert_matched
from .statistics import interval, paired_means, weights_for_clusters


def field_stats(a, b):
    u, v = soft(a), soft(b)
    length = np.linalg.norm(u) * np.linalg.norm(v)
    if length <= 1.0e-14:
        raise ValueError("Missing soft projection")
    cosine = float(np.clip((u * v).sum() / length, -1.0, 1.0))
    return dict(
        rms_v1=soft_rms(u),
        rms_pes=soft_rms(v),
        cosine=cosine,
        angle_deg=float(np.rad2deg(np.arccos(cosine))),
        change_rms=soft_rms(u - v),
        rank=len(a["joint_coefficients_angstrom"]["proposal"]),
        modes=len(a["selection"]["mode_ids"]),
    )


def starts(root, name, arm, seeds, report, decomposition=None):
    r = release("validation")
    parents = cohort(r, name)
    labs = ["v1", arm]
    tables, total, angle, paired, energies = [], defaultdict(Counter), [], defaultdict(list), []
    for seed in seeds:
        part = f"s{seed}"
        for lab in labs:
            check_study(r, root / lab / part, name, seed, parents)
        if decomposition:
            stage = load(decomposition / f"decomposition-{part}.json")
            if stage["seed"] != seed or sorted(stage["rows"]) != parents:
                raise ValueError("Different diagnostic parent set")
        for pid in parents:
            values = []
            for lab in labs:
                path = root / lab / part / pid
                plan, batch = _read_run(path)
                draws = batch["draws"]
                values.append(draws)
                cost = probe_cost(plan, draws)
                cost.update(draws=len(draws), seconds=load(path / "proposal-time.json")["seconds"])
                total[lab].update(cost)
            control, new = values
            assert_matched(new, control)
            parent_angles = []
            for i, (x, y) in enumerate(zip(control, new, strict=True)):
                info = field_stats(x, y)
                geometry = x["parent"]
                row = dict(
                    seed=seed,
                    parent=pid,
                    draw=i,
                    sites=len(geometry["species"]),
                    probes=y["force_probe_evaluations"],
                    **info,
                )
                if decomposition:
                    row.update(stage["rows"][pid][i]["delta_mev_atom"])
                tables.append(row)
                parent_angles.append(info["angle_deg"])
            if parent_angles:
                angle.append((pid, np.mean(parent_angles)))
                for k in ("rms_v1", "rms_pes"):
                    paired[k].append(np.mean([x[k] for x in tables[-len(new) :]]))
            if decomposition and control:
                energies.append([[d["delta_mev_atom"][arm] for arm in ARMS] for d in stage["rows"][pid]])
    report.parent.mkdir(parents=True, exist_ok=True)
    ids, angles = zip(*angle, strict=True)
    weights = weights_for_clusters(ids)
    result = dict(
        seeds=seeds,
        cohort=name,
        arm=arm,
        parents=len(parents),
        work=dict(total),
        angle_degrees=dict(
            mean=np.mean(angles),
            interval=interval((weights @ angles) / weights.sum(1)),
            p50_p90_p99=np.percentile([x["angle_deg"] for x in tables], [50, 90, 99]).tolist(),
        ),
        cosine=np.mean([x["cosine"] for x in tables]),
        rms=paired_means(paired["rms_v1"], paired["rms_pes"], ids, weights=weights),
    )
    if decomposition:
        e = np.array(energies)
        results = {}
        for i, key in enumerate(ARMS):

            def contrast(x, y, ids=ids, weights=weights):
                return paired_means(x.mean(1), y.mean(1), ids, weights=weights)

            a, b = e[..., 0], e[..., i]
            results[key] = dict(
                median_mev_atom=float(np.median(b)),
                below=int((b < 0.0).sum()),
                deep=int((b < -1.0).sum()),
                lower=contrast(a < 0, b < 0),
                lowering_gt1=contrast(a < -1, b < -1),
                mean_energy=contrast(a, b),
                median_change=float(np.median(b - a)),
                wins=int((b < a - 0.01).sum()),
                losses=int((b > a + 0.01).sum()),
            )
        result["unrelaxed"] = results
    save(report, result)
    write_csv(report.with_suffix(".csv"), tables)
    print(report, result["work"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/labeled"))
    parser.add_argument("--cohort", choices=["labeled", "unsolved"], default="labeled")
    parser.add_argument("--arm", default="pes")
    parser.add_argument("--seeds", type=int, nargs="+", default=[29, 47, 83])
    parser.add_argument("--report", type=Path, default=Path("reports/starts.json"))
    parser.add_argument("--decomposition", type=Path)
    args = parser.parse_args()
    starts(args.root, args.cohort, args.arm, args.seeds, args.report, args.decomposition)
