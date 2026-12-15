"""Collect out-of-fold predictions for every train parent, never validation."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save, sha
from train_joint import fold

from .cache import load_cache
from .statistics import paired_means, weights_for_clusters
from .velocity import VARIANTS

METRICS = ("signed", "amplitude", "direction", "axis_cos", "composition", "rms", "rms_mae", "rms_mean")


def cv_data(state, folder, variant, seed):
    scores = {}
    cache_hashes = set()
    for k in range(5):
        d = folder / f"s{seed}" / f"fold{k}" / variant
        plan = load(d / "plan.json")
        if (
            plan["internal_holdout"] != k
            or plan["variant"] != variant
            or plan["seed"] != seed
            or sha(d / "final.pt") != load(d / "done.json")["sha256"]
        ):
            raise ValueError("Incompatible development record")
        cache_hashes.add(plan["cache_sha256"])
        for s in load(d / "dev.json"):
            i = s["view"]
            if i in scores or fold(state["labels"][i]["formula"]) != k:
                raise ValueError("Incorrect validation fold")
            scores[i] = s
    if len(scores) != len(state["labels"]) or len(cache_hashes) != 1:
        raise ValueError("Incomplete out-of-fold ensemble")
    groups = defaultdict(list)
    for i, label in enumerate(state["labels"]):
        groups[label["parent"]].append(scores[i])

    def mean_or_nan(rows, key):
        vals = [row[key] for row in rows if key in row]
        return np.mean(vals) if vals else np.nan

    return {key: [mean_or_nan(groups[pid], key) for pid in sorted(groups)] for key in METRICS}


def summarize(state, folder, variants, seeds):
    groups = {label["parent"]: label["formula"] for label in state["labels"]}
    formulas = [groups[pid] for pid in sorted(groups)]
    weights = weights_for_clusters(formulas)
    by_seed = {}
    means = {}
    for variant in variants:
        seed_rows = [cv_data(state, folder, variant, s) for s in seeds]
        by_seed[variant] = {
            s: {k: np.nanmean(v) for k, v in row.items()} for s, row in zip(seeds, seed_rows, strict=True)
        }
        means[variant] = {k: np.mean([row[k] for row in seed_rows], axis=0) for k in METRICS}
    methods = {}
    for variant in variants:
        metrics = {
            k: paired_means(means["masked"][k], means[variant][k], formulas, weights=weights) for k in METRICS
        }
        methods[variant] = metrics
        print(variant, " ".join(f"{k}={s['conditioned']:.5f}" for k, s in metrics.items()))
    return dict(
        split="train",
        folds=5,
        seeds=seeds,
        views=len(state["labels"]),
        parents=len(groups),
        formulas=len(set(formulas)),
        metrics=methods,
        per_seed=by_seed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("results/training"))
    p.add_argument("--cache", type=Path, default=Path("results/train.pt"))
    p.add_argument("--out", type=Path, default=Path("reports/development.json"))
    p.add_argument("--seeds", nargs="+", type=int, default=[13, 17, 29])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = p.parse_args()
    save(args.out, summarize(load_cache(args.cache), args.training, args.variants, args.seeds))
