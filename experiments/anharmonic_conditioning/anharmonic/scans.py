"""Train-only study of extrapolation from the second signed pair to larger displacements."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pusher.artifacts import save
from pusher_model.anharmonic import force_response, signed_forces
from pusher_selector.dataset import checked_json
from train_joint import fold

from .data import release
from .statistics import paired_means, weights_for_clusters


def check_scan(info, samples):
    v = np.asarray(info["unit_rms_field"])
    n = len(v)
    power = np.sum(v**2, axis=1)
    if not (np.isclose(power.mean(), 1.0, atol=1e-7) and len(samples) == 9):
        raise ValueError("Invalid signed scan")
    a, fp, fm = signed_forces(samples, n)
    s = -info["harmonic_curvature_ev_a2"] / n
    f0 = samples[0]["projected_force_ev_a"] / n
    if not s > 0:
        raise ValueError("Expected a soft direction")
    # The signed archive includes capped paths and extended magnitudes.
    pos = sorted([p for p in samples if p["amplitude_A"] > 0], key=lambda p: p["amplitude_A"])
    neg = sorted([p for p in samples if p["amplitude_A"] < 0], key=lambda p: -p["amplitude_A"])
    for record in [samples[0], pos[1], neg[1]]:
        proj = np.sum(v * np.asarray(record["forces_ev_a"]))
        if not np.isclose(proj, record["projected_force_ev_a"], atol=1.0e-10):
            raise ValueError("Inconsistent projected force")
    if not (
        a == pos[1]["amplitude_A"]
        and np.isclose(2 * a, pos[2]["amplitude_A"])
        and np.isclose(a * 10 / 3, pos[3]["amplitude_A"])
    ):
        raise ValueError("Incorrect path radii")
    # All predictor inputs use only the parent or second pair. Each row also
    # contains targets at the two *larger* radii, never any relaxed outcome.
    e = np.array([[p["delta_energy_ev"] / n for p in seq[2:]] for seq in [pos, neg]])
    f = np.array([[p["projected_force_ev_a"] / n for p in seq[2:]] for seq in [pos, neg]])
    base = [
        np.log(s),
        np.log(a),
        np.log(power.max()),
        np.log(np.mean(power**2)),
        np.log(np.mean(power * info["masses_amu"])),
        np.log(n),
        np.log(len(info["selection"]["mode_ids"])),
    ]
    return (a, s, f0, fp, fm), base, e, f


def table():
    r = release("train")
    entries, seen = [], set()
    for row in r.rows("probes"):
        pid = row["parent_id"]
        if (
            row["formula"] != r.ledger[pid]["formula"]
            or row["path"] in seen
            or not re.fullmatch("data/" + re.escape(pid) + r"/path-\d+", row["path"])
        ):
            raise ValueError("Invalid training probe index")
        folder = r.folder(pid) / Path(row["path"]).name
        info = checked_json(folder / "direction.json", row["direction_sha256"])
        samples = checked_json(folder / "probes.json", row["probes_sha256"])["samples"]
        if info["selection"]["mode_ids"] != row["mode_ids"]:
            raise ValueError("Mismatched mode identifiers")
        seen.add(row["path"])
        entries.append((pid, row["formula"], *check_scan(info, samples)))
    ids, formulas, obs, base, energies, forces = map(np.asarray, zip(*entries, strict=True))
    if not all(np.isfinite(x).all() for x in [obs, base, energies, forces]):
        raise ValueError("Nonfinite scan")
    return dict(
        pid=ids,
        formula=formulas,
        measurements=obs,
        base=base,
        energies=energies,
        forces=forces,
        digest=r.hashes["probes.jsonl"],
    )


def cross_fit(x, target, weights, folds):
    """Identical ridge on normalized linear and second-order terms, per formula fold."""
    pred = np.empty_like(target)
    for k in range(5):
        train = folds != k
        w = weights[train]
        mean = np.average(x[train], weights=w, axis=0)
        sd = np.sqrt(np.average((x[train] - mean) ** 2, weights=w, axis=0))
        u = ((x - mean) / sd.clip(min=1.0e-6)).clip(-5, 5)
        i, j = np.triu_indices(x.shape[1])
        z = np.column_stack((np.ones(len(u)), u, u[:, i] * u[:, j]))
        gram = (z[train].T * w) @ z[train]
        regularizer = np.eye(len(gram)) * 0.01 * w.sum()
        regularizer[0, 0] = 0.0
        beta = np.linalg.solve(gram + regularizer, (z[train].T * w) @ target[train])
        pred[~train] = z[~train] @ beta
    return pred


def analytic_expansion(measurements, multiples=(2.0, 10 / 3)):
    """Integrate the one-dimensional projected force at the true path radius.

    The measured cubic and quartic *energy* terms are finite-radius
    approximations. They may be wildly inaccurate as extrapolants.
    """
    a, s, f0, fp, fm = measurements.T[:, :, None, None]
    x = a * np.asarray(multiples) * np.array([[1.0], [-1.0]])
    b = ((fp + fm) / 2 - f0) / a**2
    c = ((fp - fm) / 2 - s * a) / a**3
    harmonic = -x * (f0 + s * x / 2)
    return harmonic, harmonic - x**3 * (b / 3 + c * x / 4)


def reduction(values, groups):
    pids, which, count = groups
    return np.bincount(which, weights=values, minlength=len(pids)) / count


def diagnose(d):
    ids, formulas = d["pid"], d["formula"]
    counts = Counter(ids)
    n = len(ids)
    w = np.array([1 / counts[x] for x in ids]) / len(counts)
    folds = np.repeat([fold(f) for f in formulas], 2)
    a, s, f0, fp, fm = d["measurements"].T
    even, odd = force_response(*torch.from_numpy(d["measurements"]).T).numpy().T
    signs = np.tile([1, -1], n)
    base = np.column_stack((np.repeat(d["base"], 2, axis=0), np.arcsinh(signs * f0.repeat(2) / 1.0e-4)))
    full = np.column_stack((base, signs * even.repeat(2), odd.repeat(2)))
    observed = d["energies"] * 1000
    target = np.arcsinh(observed.reshape(2 * n, 2))
    metrics = {}
    accuracy = {}
    groups = np.unique(ids, return_inverse=True, return_counts=True)
    by_pid = dict(zip(ids, formulas, strict=True))
    clusters = [by_pid[pid] for pid in groups[0]]
    # One paired observation per parent, averaged over paths and signs.
    boots = weights_for_clusters(clusters)
    for name, x in [("harmonic", base), ("measured", full)]:
        z = cross_fit(x, target, w.repeat(2) / 2, folds)
        metrics[name] = []
        accuracy[name] = []
        for i in range(2):
            diff = (z[:, i] - target[:, i]).reshape(n, 2)
            e = observed[:, :, i]
            lower = z[:, i].reshape(n, 2) < 0
            accuracy[name].append(reduction((lower == (e < 0)).mean(1), groups))
            metrics[name].append(
                dict(
                    asinh_mev_rmse=np.sqrt(w @ (diff**2).mean(1)),
                    energy_lowering_accuracy=w @ (lower == (e < 0)).mean(1),
                )
            )
    paired = [
        paired_means(a, b, clusters, weights=boots)
        for a, b in zip(accuracy["harmonic"], accuracy["measured"], strict=True)
    ]
    analytic = {}
    for name, pred in zip(("quadratic", "quartic"), analytic_expansion(d["measurements"]), strict=True):
        err = np.arcsinh(pred * 1000) - np.arcsinh(observed)
        analytic[name] = [
            dict(
                asinh_mev_rmse=np.sqrt(w @ (err[:, :, i] ** 2).mean(1)),
                energy_lowering_accuracy=w @ ((pred[:, :, i] < 0) == (observed[:, :, i] < 0)).mean(1),
            )
            for i in range(2)
        ]
    # Constant small odd baseline terms can dominate near symmetric numerical ties.
    contrast = observed[:, 0] - observed[:, 1]
    asymmetry = []
    for gap in contrast.T:
        keep = abs(gap) > 0.1
        asymmetric = np.sign(gap[keep]) == -np.sign(even[keep])
        asymmetry.append(
            dict(
                paths=int(keep.sum()),
                threshold_mev=0.1,
                favored_sign_accuracy=np.average(asymmetric, weights=w[keep]),
            )
        )
    return dict(
        probe_index_sha256=str(d["digest"]),
        paths=n,
        parents=len(counts),
        formulas=len(set(formulas)),
        folds=5,
        split="train",
        signed=2 * n,
        radii=[float(x) for x in np.percentile(a, [0, 50, 100])],
        capped=int((a < 0.075 - 1.0e-10).sum()),
        extended=int((a > 0.075 + 1.0e-10).sum()),
        larger_radius_multipliers=[2.0, 10 / 3],
        extrapolation=metrics,
        asymmetry=asymmetry,
        analytic=analytic,
        paired_lowering=paired,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports/scans.json"))
    args = p.parse_args()
    data = table()
    result = diagnose(data)
    save(args.out, result)
    print(result)
