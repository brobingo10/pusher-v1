"""Fit the four selection heads and report out-of-fold, logged-action diagnostics."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import Release
from .fit import examples, fit, scores
from .observations import build, fold, read
from .policy import SAMPLING
from .replay import logged


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def replay_report(families, models, primary_only):
    config = dict(uniform=dict(control="uniform"), deepest=dict(control="deepest"),
                  unlearned=dict(SAMPLING, control="unlearned"),
                  independent=dict(SAMPLING, repulsion=0.), learned=SAMPLING)
    rows = [logged(f, model, list(config.values()), primary_only=primary_only)
            for f, model in zip(families, models, strict=True)]
    values = [r for r in rows if r is not None]
    table = np.stack(values).sum(axis=0)
    return dict(parents=len(values), excluded=len(rows)-len(values), draws_per_parent=4,
                totals={name: dict(strict=r[0], qualifying=r[1], successful=r[2], strict_successful=r[3])
                        for name, r in zip(config, table, strict=True)})


def validate(families, models):
    """Use out-of-fold models for train. Validation receives the frozen full fit."""
    return dict(primary_logged=replay_report(families, models, True),
                all_logged=replay_report(families, models, False))


def train(release, cache, out, workers, *, primary_only=True, penalty=.03, comparison_weight=1.):
    if release.split != "train":
        raise ValueError("Fitting requires the training split")
    if release.identity["physics"].get("fixed_cell") is False:
        raise ValueError("Use pusher train-selector-vc for the variable-cell release")
    if "attempts.jsonl" not in release.hashes:
        raise ValueError("Selector fitting requires the original release with logged primary attempts")
    if not cache.exists():
        build(release, cache, workers)
    header, families = read(cache, "train")
    if (header["data"] != release.identity or {f.pid for f in families} != set(release.grouped("probes"))
            or any(release.ledger[f.pid]["formula_key"] != f.formula for f in families)):
        raise ValueError("Training release and cached families disagree")
    out.mkdir(exist_ok=False, parents=True)
    records = [examples(f, primary_only=primary_only) for f in families]
    assignments = np.array(list(map(fold, families)))
    options = dict(penalty=penalty, comparison_weight=comparison_weight)
    folds, metrics = [], []
    for i in range(5):
        fitted = fit([r for j, r in zip(assignments, records, strict=True) if j != i], **options)
        held = [r for j, r in zip(assignments, records, strict=True) if j == i]
        folds.append(dict(fitted, sampling=SAMPLING))
        metrics.append(scores(fitted, held))
        write_json(out / f"fold-{i}.json", folds[-1])
    average = {}
    for k in metrics[0]:
        weights = [m[k]["parents"] for m in metrics]
        average[k] = dict(parents=sum(weights), mean=np.average([m[k]["mean"] for m in metrics], weights=weights))
    cv = validate(families, [folds[i] for i in assignments])
    write_json(out / "development.json", dict(average=average, by_fold=metrics, **cv))
    counts = Counter()
    for f in families:
        labels = [a for t in f.trials if not primary_only or not t["stage"] for a in t["labels"]]
        counts.update(parents=1, direct_signed=len(labels), successful=sum(bool(a) for a in labels),
                      direct_targets=len(set(labels)-{0}), strict=sum(f.targets[a-1]["strict"] for a in labels if a))
    model = fit(records, **options)
    model.update(sampling=SAMPLING, data=release.identity, trained_on="train",
                 primary_only=primary_only, counts=counts,
                 formulas=len({f.formula for f in families}),
                 groups={name: sum(len(r[name]) for r in records) for name in records[0]})
    write_json(out / "selector.json", model)
    print(json.dumps(dict(counts=counts, **cv), indent=2))


def configure(parser):
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--penalty", type=float, default=.03)
    parser.add_argument("--comparison-weight", type=float, default=1.)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--primary-only", action="store_true", default=True,
                       help="Exclude adaptive searches (default and released selector)")
    stage.add_argument("--all-stages", dest="primary_only", action="store_false",
                       help="Sensitivity fit including adaptive searches")


def execute(parser, args):
    if args.workers < 1:
        parser.error("Choose at least one worker")
    if args.cache is None:
        args.cache = args.out.with_name(args.out.name + "-observations.jsonl.gz")
    train(Release(args.snapshot, "train"), args.cache, args.out, args.workers,
          primary_only=args.primary_only, penalty=args.penalty, comparison_weight=args.comparison_weight)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    execute(parser, parser.parse_args())
