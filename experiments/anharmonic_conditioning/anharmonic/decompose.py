"""Post-hoc 2 x 2 decomposition of proposal energy into radius and direction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pusher.artifacts import bind, load, save, sha
from pusher.physics import atoms
from pusher.pipeline import _read_run
from pusher.runtime import Config, Session
from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.joint_flow import JOINT_SETTINGS

from .data import TACE
from .propose import assert_matched
from .statistics import paired_means, weights_for_clusters

ARMS = ("v1", "radius", "direction", "pes")


def soft(draw):
    b = np.asarray(draw["coefficient_basis"])
    x = np.asarray(draw["joint_coefficients_angstrom"]["proposal"])
    return (b @ x).reshape(-1, 3)


def soft_rms(x):
    return np.linalg.norm(x) / np.sqrt(len(x))


def transfer(base, donor, amplitude):
    """Fix the direction, exchange projected Cartesian RMS, preserve transverse field."""
    u = soft(donor)
    requested = soft_rms(soft(amplitude))
    if soft_rms(u) < 1.0e-12:
        raise ValueError("Unresolved soft direction")
    u *= requested / soft_rms(u)
    ratio = max(
        1.0,
        requested / JOINT_SETTINGS["max_rms_angstrom"],
        np.linalg.norm(u, axis=-1).max() / JOINT_SETTINGS["max_site_angstrom"],
    )
    u /= ratio
    b = np.asarray(base["coefficient_basis"])
    source = np.asarray(base["source_cartesian_angstrom"])
    x = base["joint_coefficients_angstrom"]["source"]
    steps = FLOW_SETTINGS["steps"]
    decay = (1 - JOINT_SETTINGS["orthogonal_decay"] / steps) ** steps
    field = u + decay * (source - (b @ x).reshape(source.shape))
    parent = base["parent"]
    field -= np.average(field, axis=0, weights=atoms(parent).get_masses())
    frac = np.asarray(parent["fractional_coordinates"])
    delta = np.linalg.solve(parent["lattice_columns_angstrom"], field.T).T
    wrapped = (frac + delta) % 1.0
    wrapped[wrapped >= 1.0] = 0.0
    return dict(parent, fractional_coordinates=wrapped.tolist()), float(ratio)


def quartet(a, b):
    # Keep published starts exactly as emitted. A recalculated diagonal element
    # must agree within v1's fractional-coordinate regression tolerance.
    for draw in (a, b):
        diagonal, _ = transfer(a, draw, draw)
        ds = np.asarray(diagonal["fractional_coordinates"]) - np.asarray(
            draw["geometry"]["fractional_coordinates"]
        )
        if np.abs(ds - np.rint(ds)).max() > 2.0e-6:
            raise ValueError("Swapping identical inputs did not reproduce the proposal")
    radius, a_cap = transfer(a, a, b)
    direction, b_cap = transfer(a, b, a)
    return [a["geometry"], radius, direction, b["geometry"]], (a_cap, b_cap)


def measure_pair(a, b, calc):
    geoms, caps = quartet(a, b)
    p = a["parent"]
    n = len(p["species"])
    e0 = float(atoms(p, calc).get_potential_energy())
    energies = [(float(atoms(g, calc).get_potential_energy()) - e0) * 1000 / n for g in geoms]
    if not np.isfinite(energies).all():
        raise ValueError("Nonfinite diagnostic energy")
    return dict(delta_mev_atom=dict(zip(ARMS, energies, strict=True)), sites=n, cap_ratios=list(caps))


def summarize(rows):
    values = np.array(
        [[[d["delta_mev_atom"][name] for name in ARMS] for d in group] for group in rows.values() if group]
    )
    ids = [pid for pid, group in rows.items() if group]
    weights = weights_for_clusters(ids)
    baseline = values[..., 0]
    summary = {}
    for i, key in enumerate(ARMS):
        arm = values[..., i]

        def paired(a, b):
            return paired_means(a.mean(1), b.mean(1), ids, weights=weights)

        summary[key] = dict(
            median_mev_atom=float(np.median(arm)),
            lower=int((arm < 0).sum()),
            deep=int((arm < -1).sum()),
            lower_change=paired(baseline < 0, arm < 0),
            deep_change=paired(baseline < -1, arm < -1),
            mean_change=paired(baseline, arm),
            median_paired_change=float(np.median(arm - baseline)),
            beats_v1=int((arm < baseline - 0.01).sum()),
            loses_to_v1=int((arm > baseline + 0.01).sum()),
        )
    caps = np.array([d["cap_ratios"] for group in rows.values() for d in group])
    return dict(
        draws=int(baseline.size),
        parents=len(ids),
        diagnostic_energy_requests=5 * int(baseline.size),
        diagnostic_atom_requests=5 * sum(d["sites"] for group in rows.values() for d in group),
        methods=summary,
        additional_clips=(caps > 1.000001).sum(0).tolist(),
        median_radius_effect=float(
            np.median((values[..., 1] - baseline + values[..., 3] - values[..., 2]) / 2)
        ),
        median_direction_effect=float(
            np.median((values[..., 2] - baseline + values[..., 3] - values[..., 1]) / 2)
        ),
    )


def evaluate(args):
    session = Session(Config(tace=TACE, device=args.device))
    for seed in args.seeds:
        sub = f"s{seed}"
        a, b = (args.root / arm / sub for arm in ("v1", args.arm))
        parents = load(a / "study.json")["parents"]
        if parents != load(b / "study.json")["parents"]:
            raise ValueError("Different cohort")
        out = args.out / sub
        rows = {}
        for pid in parents:
            _, control = _read_run(a / pid)
            _, measured = _read_run(b / pid)
            assert_matched(control["draws"], measured["draws"])
            bind(
                out / pid / "receipts.json",
                {k: sha(loc / pid / "receipt.json") for k, loc in [("v1", a), ("pes", b)]},
            )
            path = out / pid / "starts.json"
            if not path.is_file():
                values = [
                    measure_pair(x, y, session.calc)
                    for x, y in zip(control["draws"], measured["draws"], strict=True)
                ]
                save(path, values)
            rows[pid] = load(path)
        summary = summarize(rows)
        save(
            args.report / f"decomposition-{sub}.json",
            dict(seed=seed, arm=args.arm, summary=summary, rows=rows),
        )
        print(seed, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/labeled"))
    p.add_argument("--arm", default="pes")
    p.add_argument("--seeds", type=int, nargs="+", default=[29, 47, 83])
    p.add_argument("--out", type=Path, default=Path("results/decomposition"))
    p.add_argument("--report", type=Path, default=Path("reports"))
    p.add_argument("--device", default="cuda:0")
    evaluate(p.parse_args())
