"""Render paired scientific figures from the reviewable study reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK = "#172939"
GREY = "#516371"
GRID = "#DFE6EA"
TEAL = "#006F65"
LIGHT = "#9FD7CA"
BLUE = "#366795"
ORANGE = "#AD582B"


def read(path):
    return json.loads(path.read_text())


def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": GREY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.color": GREY,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.labelsize": 9,
            "axes.axisbelow": True,
            "axes.unicode_minus": True,
        }
    )


def export(fig, f):
    fig.savefig(f.with_suffix(".png"), facecolor="white", dpi=180)
    fig.savefig(f.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def effect(ax, labels, data, title, legend, reference=0.0, colors=None, fmt=None):
    y = np.arange(len(labels))[::-1]
    if colors is None:
        colors = [TEAL] * len(labels)
    ax.axvline(reference, color="#657582", linewidth=1.1, linestyle="--")
    for i, (center, band) in enumerate(data):
        if center is None or band is None:
            continue
        a, b = band
        ax.plot([a, b], [y[i]] * 2, color=colors[i], lw=2.8, solid_capstyle="round")
        ax.scatter(center, y[i], s=74, c=colors[i], edgecolor="white", linewidth=1.35, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.58, len(labels) - 0.42)
    ax.grid(axis="x", lw=0.7, color=GRID)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    if fmt:
        ax.xaxis.set_major_formatter(FuncFormatter(fmt))
    ax.set_title(title, loc="left")
    ax.set_xlabel(legend, labelpad=10)
    ax.margins(x=0.09)


def setup(fig, title, subtitle):
    fig.text(0.036, 0.924, title, weight="bold", fontsize=17)
    fig.text(0.036, 0.863, subtitle, color=GREY, fontsize=10.5)
    fig.add_artist(plt.Line2D([0.036, 0.967], [0.813, 0.813], transform=fig.transFigure, color=GRID, lw=1))


def learning(folder):
    cv = read(folder / "development.json")["metrics"]["scaled_vector"]
    with (folder / "coefficients/scores.csv").open(newline="") as table:
        scores = {
            (r["view"], r["metric"]): (float(r["change"]), [float(r["lo"]), float(r["hi"])])
            for r in csv.DictReader(table)
            if (r["training_seed"], r["baseline"], r["variant"]) == ("13", "masked", "scaled_vector")
            and r["metric"] in ("amplitude", "direction")
        }
    fig = plt.figure(figsize=(13, 5.6))
    setup(
        fig,
        "Where the force probes help",
        "Changes are relative to Pusher v1.0. A negative score change favors the conditioned model.",
    )
    axes = [fig.add_axes([x, 0.255, w, 0.421]) for x, w in ((0.114, 0.193), (0.402, 0.173), (0.715, 0.245))]
    for ax, key, name in zip(
        axes[:2], ("amplitude", "direction"), ("Mode amplitudes", "Unit directions"), strict=True
    ):
        data = [(cv[key]["delta"], cv[key]["interval"]), scores["scheduled", key], scores["archive", key]]
        effect(
            ax,
            ["Train folds", "Parent only", "Archive"],
            data,
            name,
            "Change in energy score",
            colors=[BLUE, TEAL, TEAL],
        )
    axes[1].set_xticks([-0.005, 0.0, 0.005], ["−0.005", "0", "+0.005"])
    ax = axes[2]
    primary = read(folder / "starts.json")["unrelaxed"]
    options = [
        primary["v1"],
        read(folder / "starts-mixed-all.json")["unrelaxed"]["pes"],
        primary["pes"],
        read(folder / "starts-quartic-all.json")["unrelaxed"]["pes"],
    ]
    y = np.arange(len(options))[::-1]
    ax.barh(y, [m["below"] for m in options], color=LIGHT, height=0.56)
    ax.barh(y, [m["deep"] for m in options], color=TEAL, height=0.56)
    for i, m in enumerate(options):
        ax.text(m["deep"] - 9, y[i], str(m["deep"]), va="center", ha="right", color="white", weight="bold")
        ax.text(m["below"] + 6, y[i], str(m["below"]), va="center", ha="left", color=INK)
    ax.set_yticks(y, ["v1.0", "Mixed", "v1.1", "Quartic"])
    ax.set_xticks([0, 102, 204, 306, 408])
    ax.set_xlim(0, 440)
    ax.set_title("Lower-energy starts", loc="left")
    ax.set_xlabel("Starts out of 408", labelpad=10)
    ax.grid(axis="x", lw=0.7, color=GRID)
    fig.text(
        0.036, 0.10, "Dots show paired means with 95% formula-bootstrap intervals.", color=GREY, fontsize=9
    )
    fig.text(
        0.036,
        0.051,
        "Train folds average three fits. Both validation diagnostics use the production training seed.",
        color=GREY,
        fontsize=9,
    )
    fig.text(0.651, 0.10, "Dark bars count drops over 1 meV/atom.", color=TEAL, fontsize=9, weight="bold")
    fig.text(
        0.651, 0.051, "Light bars include all drops across three sampling seeds.", color=GREY, fontsize=9
    )
    export(fig, folder / "conditioning")


def physical(folder):
    metrics, labels, colors = [], [], []
    labeled = read(folder / "labeled/comparison.json")
    for s, x in labeled["per_seed"].items():
        labels.append(f"Seed {s}")
        metrics.append(x)
        colors.append(TEAL)
    labels.append("Three seeds")
    metrics.append(labeled["all_budgets"])
    colors.append(INK)
    for name, label, color in (
        ("single", "One draw", BLUE),
        ("physical-unsolved", "Prior misses", BLUE),
        ("quartic-all", "Quartic", ORANGE),
    ):
        report = read(folder / name / "comparison.json")
        labels.append(label)
        metrics.append(report["all_budgets"])
        colors.append(color)
    fig = plt.figure(figsize=(13, 6.1))
    setup(
        fig,
        "Distinct minima and cost after final verification",
        "Each row compares v1.1 to v1.0 except Quartic, which adjusts the v1.0 radius. Costs include unsuccessful attempts.",
    )
    left, middle, right = [
        fig.add_axes([x, 0.24, w, 0.445]) for x, w in ((0.112, 0.21), (0.426, 0.21), (0.74, 0.215))
    ]
    vals = [(s["paired"]["strict"]["delta"], s["paired"]["strict"]["interval"]) for s in metrics]
    effect(
        left,
        labels,
        vals,
        "Distinct strict minima",
        "Change per budget   ·   higher is better",
        colors=colors,
    )
    for ax, cost, label in (
        (middle, "calls", "Force calls per minimum"),
        (right, "atom_calls", "Evaluated atoms per minimum"),
    ):
        values = [x["per_strict"][cost] for x in metrics]
        data = [(v["ratio"], v["ratio_ci"]["interval"]) for v in values]
        effect(
            ax,
            labels,
            data,
            label,
            "Ratio to v1.0   ·   lower is better",
            reference=1.0,
            colors=colors,
            fmt=lambda v, _: f"{v:.2f}×",
        )
    # Use the same range for both costs, with a tick at the no-change ratio.
    lo = min(ax.get_xlim()[0] for ax in (middle, right))
    hi = max(ax.get_xlim()[1] for ax in (middle, right))
    step = next(s for s in (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1, 2) if hi - lo <= 5 * s)
    ticks = 1 + step * np.arange(np.ceil((lo - 1) / step), 1 + np.floor((hi - 1) / step))
    for ax in (middle, right):
        ax.set_xticks(ticks)
        ax.set_xlim(lo, hi)
    fig.text(
        0.036,
        0.10,
        "Four proposals per budget except One draw. Three seeds, One draw and Quartic each cover 34 parents with seeds 29, 47 and 83.",
        color=GREY,
        fontsize=9,
    )
    fig.text(
        0.036,
        0.056,
        "Prior misses cover 102 other parents with seed 29. Bars show 95% intervals from paired resampling of whole formulas.",
        color=GREY,
        fontsize=9,
    )
    export(fig, folder / "physical")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--physical", action="store_true")
    args = p.parse_args()
    style()
    learning(args.reports)
    if args.physical:
        physical(args.reports)
