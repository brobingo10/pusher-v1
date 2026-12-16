"""Recompute the paired primary estimates from release counts with NumPy alone.

Run "python reanalyze.py" next to portfolios.csv. No inputs for inference,
model weights, material identifiers or archived geometries are needed.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BASELINES = ("V1", "LowK", "Low1")
ARMS = ("VC", *BASELINES)
COLUMNS = ("strict", "atoms", "calls", "groups", "qualified", "covered", "multiple", "wide")


def load_counts(file):
    with Path(file).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {}
    for row in rows:
        key = (row["case"], row["arm"])
        if key in index or int(row["draws"]) != 4:
            raise ValueError("Repeated portfolio or inconsistent draw budget")
        values = {k: int(row[k]) for k in COLUMNS}
        count = values["strict"]
        if not (
            0 <= count <= values["qualified"] <= values["groups"] <= 4
            and 0 <= values["wide"] <= count
            and values["covered"] == int(count > 0)
            and values["multiple"] == int(count > 1)
            and values["atoms"] == int(row["relax_atoms"]) + int(row["phonon_atoms"])
            and values["calls"] == int(row["relax_calls"]) + int(row["phonon_calls"])
            and values["atoms"] >= values["calls"] > 0
        ):
            raise ValueError(f"Invalid counts for {key}")
        index[key] = list(values.values())
    methods = sorted({m for _, m in index} - set(ARMS))
    arms = [*ARMS, *methods]
    cases = sorted({case for case, _ in index})
    if not cases or any((i, a) not in index for i in cases for a in arms):
        raise ValueError("Expected complete paired portfolios")
    return arms, np.asarray([[index[i, a] for a in arms] for i in cases], dtype=np.int64)


def rates(y):
    return 1e6 * y[..., 0] / y[..., 1]


def relative(y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return y[..., 0, None] / y[..., 1:4]


def interval(samples, alpha):
    if not np.isfinite(samples).all():
        return [None, None]
    return np.quantile(samples, [alpha / 2, 1 - alpha / 2], method="linear").tolist()


def bootstrap(values, draws):
    """Draw complete matched parents and sum raw outcomes and costs before division."""
    rng = np.random.default_rng(104729)
    n = len(values)
    out = np.empty((draws, values.shape[1]))
    pairs = np.ascontiguousarray(values[:, :, :2])
    for start in range(0, draws, 512):
        block = out[start : start + 512]
        selected = rng.integers(n, size=(len(block), n))
        block[:] = rates(pairs[selected].sum(axis=1))
    return out


def randomization(values, reps):
    """Swap both outcomes and work in each pair under the sharp exchangeability null."""
    rng = np.random.default_rng(104730)
    focal = values[:, 0, :2]
    rest = values[:, 1:4, :2]
    observed = np.abs(rates(focal.sum(0)) - rates(rest.sum(0)))
    differences = focal[:, None, :] - rest
    exceeds = np.zeros(3, dtype=int)
    for start in range(0, reps, 1024):
        swap = rng.integers(0, 2, size=(min(reps - start, 1024), len(values)), dtype=np.int8)
        changes = np.einsum("bp,pak->bak", swap, differences)
        left = focal.sum(0) - changes
        right = rest.sum(0) + changes
        exceeds += (abs(rates(left) - rates(right)) >= observed * (1 - 1e-12)).sum(0)
    raw = (exceeds + 1) / (reps + 1)
    adjusted = np.zeros(3)
    previous = 0.0
    for count, i in enumerate(np.argsort(raw)):
        previous = min(1.0, max(previous, raw[i] * (3 - count)))
        adjusted[i] = previous
    return raw, adjusted


def analyze(path, resamples=50000, permutations=100000):
    arms, x = load_counts(path)
    totals = x.sum(0)
    point = rates(totals)
    trial = bootstrap(x, resamples)
    ratios = relative(trial)
    p, holm = randomization(x, permutations)
    summaries = {}
    for i, a in enumerate(arms):
        row = dict(zip(COLUMNS, map(int, totals[i]), strict=True))
        row.update(
            per_million_atoms=float(point[i]),
            interval95=interval(trial[:, i], 0.05),
            per_100k_calls=1e5 * row["strict"] / row["calls"],
        )
        summaries[a] = row
    contrasts = {}
    for j, a in enumerate(BASELINES):
        lo, hi = interval(ratios[:, j], 0.05 / 3)
        contrasts[a] = dict(
            vc_ratio=float(point[0] / point[j + 1]) if point[j + 1] else None,
            interval95=interval(ratios[:, j], 0.05),
            family_interval=[lo, hi],
            difference=float(point[0] - point[j + 1]),
            difference95=interval(trial[:, 0] - trial[:, j + 1], 0.05),
            exchange_p=float(p[j]),
            holm_p=float(holm[j]),
            conclusion=(
                "undefined" if lo is None else "improved" if lo > 1 else "lower" if hi < 1 else "inconclusive"
            ),
        )
    return dict(
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        parents=len(x),
        partial=len(x)<211,
        status="Exploratory partial test" if len(x)<211 else "Complete",
        arms=summaries,
        vc_vs=contrasts,
        bootstrap=resamples,
        randomizations=permutations,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=Path(__file__).with_name("portfolios.csv"))
    print(json.dumps(analyze(parser.parse_args().file), indent=2, allow_nan=False))
