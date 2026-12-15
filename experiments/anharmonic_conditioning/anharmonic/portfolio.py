"""Score the actual four-proposal ensembles in a common space across cells.

A finite Fourier transform over the source-image cosets embeds any commensurate
displacement in the space of periodic fields on the original parent. We can
compare full displacements even when the cells differ. No eigenproblems,
force data, or projection of a target into a chosen subset are required.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from math import gcd
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save
from pusher_model.joint_data import periodic_average

from .data import release, snapshot
from .propose import assert_matched
from .statistics import paired_means, weights_for_clusters


def characters(matrix):
    """Generate H^{-T} Z^3 modulo Z^3, as reduced integer tuples."""
    d = int(round(np.linalg.det(matrix)))
    if d < 1:
        raise ValueError("Expected a positive generation cell")
    # Rows of d H^{-1} are the transposed character generators.
    steps = np.rint(d * np.linalg.inv(matrix)).astype(int)
    origin = (0, 0, 0)
    queue, seen = [origin], {origin}
    while queue:
        prev = queue.pop()
        for step in steps:
            nxt = tuple((prev + step) % d)
            if nxt not in seen:
                queue.append(nxt)
                seen.add(nxt)
    if len(seen) != d:
        raise ValueError("Incorrect reciprocal cosets")
    for num in sorted(seen):
        j = gcd(d, *num)
        yield (*[int(x // j) for x in num], d // j)


def transform(field, selection):
    """Return Fourier coefficients in Cartesian RMS units by source site."""
    site = np.asarray(selection["source_site"])
    image = np.asarray(selection["source_image"])
    n = int(site.max() + 1)
    d = len(field) // n
    if len(field) != n * d or not (np.bincount(site) == d).all():
        raise ValueError("Incomplete site map")
    result = {}
    for key in characters(selection["generation_matrix"]):
        phase = np.exp(-2j * np.pi * (image @ np.array(key[:3])) / key[3])
        v = np.zeros((n, 3), complex)
        np.add.at(v, site, field * phase[:, None])
        result[key] = v.ravel() / (d * np.sqrt(n))
    norm2 = sum(np.vdot(v, v).real for v in result.values())
    if not np.isclose(norm2, (field**2).sum() / len(field), atol=1.0e-11, rtol=1.0e-10):
        raise ValueError("Parseval check failed")
    return result


def distances(fields):
    """Signed chord lengths and translation-averaged outer-product distances."""
    keys = sorted({q for f in fields for q in f})
    blank = np.zeros_like(next(iter(fields[0].values())))
    x = np.array([[f.get(q, blank) for q in keys] for f in fields])
    gram = np.einsum("iqp,jqp->ijq", x.conj(), x)
    power = np.einsum("iiq->iq", gram).real
    norm = np.sqrt(power.sum(-1))
    if np.min(norm) <= 1.0e-10:
        raise ValueError("Unresolved whole-field direction")

    def gap(square_norm, dot):
        dist = np.sqrt(np.maximum(0.0, square_norm[:, None] + square_norm[None, :] - 2 * dot))
        np.fill_diagonal(dist, 0.0)
        return dist

    units = gram / (norm[:, None, None] * norm[None, :, None])
    share = power / norm[:, None] ** 2
    # Block-diagonal projector after averaging over parent translations.
    axis = gap((share**2).sum(-1), (abs(units) ** 2).sum(-1))
    return dict(
        rms=np.abs(norm[:, None] - norm[None, :]),
        signed=gap(norm**2, gram.real.sum(-1)),
        direction=gap(np.ones_like(norm), units.real.sum(-1)),
        axes=axis,
        q_amplitude=gap(norm**2, np.sqrt(power) @ np.sqrt(power).T),
        q_share=gap((share**2).sum(-1), share @ share.T),
    )


def evaluate_parent(draws, targets):
    starts = [(np.asarray(d["final_cartesian_angstrom"]), d["selection"]) for d in draws]
    all_fields = [*starts, *targets]
    transformed = [transform(field, sel) for field, sel in all_fields]
    matrices = distances(transformed)
    # Independent real-space check against v1's periodic average for every
    # target and draw. It also checks cross-cell phase and origin conventions.
    n = len(starts)
    largest_error = 0.0
    for j, (field, sel) in enumerate(targets, n):
        for i, (start, chosen) in enumerate(starts):
            cross = (start * periodic_average(field, sel, chosen)).sum() / len(start)
            expected = (field**2).sum() / len(field) + (start**2).sum() / len(start) - 2 * cross
            largest_error = max(largest_error, abs(matrices["signed"][i, j] ** 2 - expected))
    if largest_error > 1.0e-10:
        raise ValueError("Fourier and periodic-average metric disagree")
    # Exact energy score of the delivered finite ensemble. Portfolio members
    # are dependent and are not treated as iid replicates.
    result = {}
    for name, d in matrices.items():
        result[name + "_target"] = float(d[:n, n:].mean())
        result[name + "_spread"] = float(0.5 * d[:n, :n].mean())
        result[name] = result[name + "_target"] - result[name + "_spread"]
    return result, largest_error


def run(root, arm, seeds):
    r = release("validation")
    targets = defaultdict(list)
    formulas = {}
    for row, cell, field in snapshot(r).pairs("validation"):
        targets[row["parent_id"]].append((field, cell.selection))
        formulas[row["parent_id"]] = row["formula"]
    rows = []
    for seed in seeds:
        for pid, references in targets.items():
            pair = [load(root / name / f"s{seed}" / pid / "draws.json")["draws"] for name in ("v1", arm)]
            assert_matched(*pair)
            if any(len(batch) != 4 for batch in pair):
                raise ValueError("Expected four starts per validation parent")
            scores = [evaluate_parent(batch, references) for batch in pair]
            rows.append(
                dict(
                    parent=pid,
                    formula=formulas[pid],
                    seed=seed,
                    labels=len(references),
                    v1=scores[0][0],
                    conditioned=scores[1][0],
                    max_parseval_error=max(s[1] for s in scores),
                )
            )

    def summarize(rows):
        ids = [row["formula"] for row in rows]
        w = weights_for_clusters(ids)
        return {
            key: paired_means(
                [r["v1"][key] for r in rows], [r["conditioned"][key] for r in rows], ids, weights=w
            )
            for key in rows[0]["v1"]
        }

    return dict(
        parents=len(targets),
        arm=arm,
        seeds=seeds,
        per_seed={s: summarize([row for row in rows if row["seed"] == s]) for s in seeds},
        all_budgets=summarize(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/labeled"))
    p.add_argument("--out", type=Path, default=Path("reports/portfolio.json"))
    p.add_argument("--arm", default="pes")
    p.add_argument("--seeds", nargs="+", type=int, default=[29, 47, 83])
    args = p.parse_args()
    result = run(args.root, args.arm, args.seeds)
    save(args.out, result)
    print(result["all_budgets"])
