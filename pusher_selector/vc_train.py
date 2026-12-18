"""Fit all four v1 Portfolio heads. Use variable-cell outcomes only.

Stratify by simultaneous restart and staged transfer. A separate nuisance offset
absorbs the large difference in sampling rates. Export only the simultaneous
intercept. Fold selection uses reduced formulas, solely within the train split.
"""

import hashlib
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

from pusher.artifacts import bind, sha
from pusher_selector.dataset import Release
from pusher_selector.features import CELL, OVERLAP, SET
from pusher_selector.fit import FORMAT, Group, binary, conditional, predict
from pusher_selector.policy import SAMPLING, load_model

from .vc_labels import MANIFEST, SNAPSHOT, extract, table

FEATURES = dict(cell=CELL, modes=SET, duplicate=OVERLAP)
PHASES = ("expand01", "transfer")
HEADS = tuple(FEATURES) + ("power",)
FOLDS = 5


def fold(composition):
    return int(hashlib.sha256(composition.encode()).hexdigest(), 16) % FOLDS


def group(arr, targets):
    return Group(np.asarray(arr, float), np.asarray(targets, float))


def records(family):
    """Make matched comparisons inside a single parent, cell and launch regime."""
    out = {p: {k: [] for k in HEADS} for p in PHASES}
    for phase, r in out.items():
        observations = defaultdict(lambda: defaultdict(list))
        xcell, xmode = {}, {}
        for a in family["actions"]:
            if a["phase"] != phase:
                continue
            key = tuple(a["cell"])
            ids = tuple(a["ids"])
            if not (xcell.setdefault(key, a["x"]) == a["x"]):
                raise ValueError("Conflicting features for the same generation cell")
            if not (xmode.setdefault(ids, a["m"]) == a["m"]):
                raise ValueError("Conflicting features for the same mode set")
            observations[key][ids].append(a["hit"])
        X, Y = [], []
        for key, choices in observations.items():
            # Average repeated orientations first, then distinct observed mode sets.
            values = [np.mean(y) for y in choices.values()]
            X.append(xcell[key])
            Y.append(np.mean(values))
            if len(choices) > 1:
                r["modes"].append(group([xmode[ids] for ids in choices], values))
        if X:
            r["cell"].append(group(X, Y))
        pairs = defaultdict(list)
        xx = {}
        for a in family["overlaps"]:
            if a["phase"] != phase:
                continue
            key = (tuple(a["left"]), tuple(a["right"]))
            if not (xx.setdefault(key, a["x"]) == a["x"]):
                raise ValueError("Conflicting features for a pair of cells")
            pairs[key].append(a["same"])
        if pairs:
            r["duplicate"].append(group(list(xx.values()), [np.mean(y) for y in pairs.values()]))
        for target in family["power"]:
            if target["phase"] == phase:
                g = group(target["x"], target["y"])
                g.weight = target["strength"]
                r["power"].append(g)
        for arr in r.values():
            mass = sum(g.weight for g in arr)
            for g in arr:
                g.weight /= mass
    return dict(
        pid=family["pid"],
        root=family["root"],
        formula=family["formula"],
        fold=fold(family["formula"]),
        data=out,
    )


def train_head(rows, name, penalty, compare, aux):
    """Weight parents within a regime equally and keep the old feature interface."""
    groups = []
    binary_task = name != "power"
    for r in rows:
        active = [p for p in PHASES if r["data"][p][name] and (p == "expand01" or aux > 0)]
        for p in active:
            scale = 1.0 if p == "expand01" else aux
            for g in r["data"][p][name]:
                x = g.x
                if aux > 0 and binary_task:
                    x = np.column_stack([x, np.full(len(g.y), int(p == "transfer"), float)])
                groups.append(Group(x, g.y, scale * g.weight / len(active)))
    if not binary_task:
        return conditional(groups, penalty), None
    features = FEATURES[name] + (("stage_offset",) if aux > 0 else ())
    head = binary(groups, features, penalty, compare)
    offset = None
    if aux > 0:
        if not (head["features"].pop() == "stage_offset"):
            raise ValueError("Missing staged-transfer offset")
        center, scale, coef = [head[k].pop() for k in ("center", "scale", "coef")]
        shift = [float(np.clip((v - center) / scale, -4.0, 4.0) * coef) for v in (0.0, 1.0)]
        head["intercept"] += shift[0]
        offset = shift[1] - shift[0]
    return head, offset


def losses(rows, name, model):
    """Held-out formula losses on restarts. Power is available on both sources."""
    result = []
    for r in rows:
        vals = []
        for ph in PHASES if name == "power" else ("expand01",):
            for g in r["data"][ph][name]:
                z = predict(model, g.x)
                if name == "power":
                    loss = -float(g.y @ log_softmax(z))
                else:
                    loss = float(np.mean(np.logaddexp(0, z) - g.y * z))
                vals.append(loss)
        if vals:
            result.append((r["formula"], np.mean(vals)))
    return result


def options(name):
    if name == "power":
        return [(0.03, 0.0, 1.0)]
    # Sparse within-cell and duplicate information favors stronger shrinkage.
    if name == "duplicate":
        return [(0.30, 0.0, 0.25)]
    if name == "modes":
        return [(0.30, 0.25, 0.5)]
    return list(itertools.product([0.03, 0.10, 0.30], [0.0, 0.25, 1.0], [0.0, 0.5, 1.0]))


def crossfit(rows, name, params):
    by_formula = defaultdict(list)
    heads = []
    for i in range(FOLDS):
        train = [r for r in rows if r["fold"] != i]
        held = [r for r in rows if r["fold"] == i]
        if not (not ({r["formula"] for r in train} & {r["formula"] for r in held})):
            raise ValueError("Formula crosses the cross-validation partition")
        model, _ = train_head(train, name, *params)
        heads.append(model)
        for formula, loss in losses(held, name, model):
            by_formula[formula].append(loss)
    values = np.array([np.mean(v) for v in by_formula.values()])
    return dict(
        head=name,
        penalty=params[0],
        comparison=params[1],
        auxiliary=params[2],
        formulas=len(values),
        logloss=float(values.mean()),
        se=float(values.std(ddof=1) / len(values) ** 0.5),
    ), heads


def train(snapshot, out, workers):
    """Rebuild the measured supervision and fit the four v1.1 heads from scratch."""
    snapshot, out = Path(snapshot).resolve(strict=True), Path(out)
    if snapshot.name != SNAPSHOT or sha(snapshot / "manifest.json") != MANIFEST:
        raise ValueError(f"Expected variable-cell release {SNAPSHOT}")
    if workers < 1:
        raise ValueError("Expected at least one CPU worker")
    release = Release(snapshot, "train")
    out.mkdir(exist_ok=False, parents=True)
    obs, digest = extract(release, out, workers)
    rows = [records(f) for f in obs]
    selector = out / "selector.json"
    if not (all(release.ledger[r["root"]]["formula_key"] == r["formula"] for r in rows)):
        raise ValueError("Family composition differs from the train ledger")
    table(out / "folds.csv", [{k: r[k] for k in ("pid", "root", "formula", "fold")} for r in rows])
    model = dict(
        format=FORMAT,
        data=release.identity,
        trained_on="train",
        sampling=SAMPLING,
        objective="Within-regime registered one-hop strict outcomes, power from default pairs",
        observations_sha=digest,
        settings={},
        counts={},
        staged_logit_offsets={},
    )
    grid = []
    folds = [dict(format=FORMAT, sampling=SAMPLING, trained_on="train", holdout=i) for i in range(FOLDS)]
    for name in HEADS:
        results = []
        for params in options(name):
            result, heads = crossfit(rows, name, params)
            results.append((result, heads, params))
        metric, heads, params = min(results, key=lambda a: a[0]["logloss"])
        for rec, _, par in results:
            rec["selected"] = params == par
            grid.append(rec)
        for m, h in zip(folds, heads, strict=True):
            m[name] = h
        model[name], model["staged_logit_offsets"][name] = train_head(rows, name, *params)
        model["settings"][name] = metric
        model["counts"][name] = {
            p: dict(
                groups=sum(len(r["data"][p][name]) for r in rows),
                parents=sum(bool(r["data"][p][name]) for r in rows),
                observations=sum(len(g.y) for r in rows for g in r["data"][p][name]),
                discordant=sum(bool(np.ptp(g.y) > 0) for r in rows for g in r["data"][p][name]),
            )
            for p in PHASES
        }
        print(name, metric, model["counts"][name], "phase offset", model["staged_logit_offsets"][name])
    table(out / "cv.csv", grid)
    for i, m in enumerate(folds):
        bind(out / f"fold-{i}.json", m)
    bind(selector, model)
    if not (load_model(selector) == model):
        raise ValueError("Round-trip check failed for selector weights")
    print(sha(selector))
    return model


def configure(parser):
    parser.add_argument("--snapshot", required=True, type=Path, help=f"full release {SNAPSHOT} with evidence")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--workers", type=int, default=4, help="CPU workers for training-label extraction")


def execute(parser, args):
    train(args.snapshot, args.out, args.workers)
