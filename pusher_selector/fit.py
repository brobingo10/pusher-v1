"""Fit outcome and redundancy models using only actions actually tried on train."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .features import BLOCK, CELL, OVERLAP, SET, describe, overlap, selection_features

FORMAT = "pusher-selector-v1"


@dataclass
class Group:
    x: np.ndarray
    y: np.ndarray
    weight: float = 1.


def _balance(groups):
    scale = sum(g.weight for g in groups)
    for g in groups:
        g.weight /= scale
    return groups


def examples(family, *, primary_only=False):
    """One total weight per parent per task. A sign gets its representative's label."""
    s = family.space
    utility = [0.] + [1. if t["strict"] else .5 for t in family.targets]
    by_stage = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    successes = defaultdict(list)
    cells = {}
    for j, trial in enumerate(family.trials):
        if primary_only and trial["stage"]:
            continue
        ids, labels = trial["ids"], trial["labels"]
        h = s.key(ids)
        if h not in cells:
            cells[h] = describe(s, h, s.folded(h))
        by_stage[trial["stage"]][h][ids].extend(utility[i] for i in labels)
        successes[h].extend((j, i) for i in labels if i)
    cell, modes, duplicate, power = [], [], [], []
    for stage in by_stage.values():
        # Repeated orientations/signs do not multiply the weight of a choice.
        values = []
        for key, observed in stage.items():
            rate = np.array([np.mean(v) for v in observed.values()])
            values.append(rate.mean())
            if len(rate) >= 2:
                modes.append(Group(selection_features(s, cells[key], list(observed)), rate))
        cell.append(Group(np.stack([cells[k].x for k in stage]), np.array(values)))
    # Compare independently launched paths first. Use signed partners only
    # when there is no second successful path within the cell.
    pairs = []
    for a, b in combinations_with_replacement(successes, 2):
        trials = (list(combinations(successes[a], 2)) if a == b else
                  [(x, y) for x in successes[a] for y in successes[b]])
        if trials:
            independent = [(x, y) for x, y in trials if x[0] != y[0]]
            same = np.mean([x[1] == y[1] for x, y in independent or trials])
            pairs.append((overlap(s, cells[a], cells[b]), same))
    if pairs:
        x, y = zip(*pairs, strict=True)
        duplicate.append(Group(np.asarray(x), np.asarray(y)))
    # Only measured characters in this daughter's cell are observable.
    # The archived *choice* of modes supplies no target here.
    for target in family.targets:
        path = int(target["branch"].split("/")[0].split("-")[1])
        if primary_only and family.trials[path]["stage"]:
            continue
        y = np.asarray(target["power"])
        if len(y) > 1 and y.sum() > 1.e-6:
            c = cells[tuple(target["key"])]
            if tuple(target["folded"]) != c.folded:
                raise ValueError("The measured wavevectors differ from the feasible folded set")
            power.append(Group(c.blocks, y/y.sum(), min(1., y.sum()/.25)))
    return dict(cell=_balance(cell), modes=_balance(modes),
                duplicate=_balance(duplicate), power=_balance(power))


def _standardize(groups):
    x = np.vstack([g.x for g in groups])
    w = np.repeat([g.weight/len(g.y) for g in groups], [len(g.y) for g in groups])
    center = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x-center)**2, axis=0, weights=w)).clip(.05)
    return center, scale, np.clip((x-center)/scale, -4, 4)


def predict(head, x):
    """Evaluate a frozen logit, including its train-only input transform."""
    z = (np.asarray(x) - head["center"]) / head["scale"]
    return np.clip(z, -4., 4.) @ head["coef"] + head["intercept"]


def _optimize(names, mean, scale, objective, intercept=True):
    solution = minimize(objective, np.zeros(len(names) + int(intercept)), method="L-BFGS-B",
                        jac=True, options=dict(ftol=1.e-12, gtol=1.e-8, maxiter=500))
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError(f"Logit optimization failed: {solution.message}")
    return dict(features=list(names), center=mean.tolist(), scale=scale.tolist(),
                coef=solution.x[:len(names)].tolist(), intercept=float(solution.x[-1]) if intercept else 0.)


def binary(groups, names, penalty, comparison_weight):
    """Bernoulli outcome loss plus conditional comparisons within each stratum.

    A comparison sees a difference of feature vectors. Parent and stage
    offsets cancel. Only discordant success/failure pairs supply evidence.
    """
    center, scale, z = _standardize(groups)
    main_x = np.column_stack([z, np.ones(len(z))])
    main_y = np.concatenate([g.y for g in groups])
    main_w = np.repeat([g.weight/len(g.y) for g in groups], [len(g.y) for g in groups])
    x, y, w = main_x, main_y, main_w/main_w.sum()
    if comparison_weight:
        comparisons = []
        start = 0
        for group in groups:
            ids = np.arange(start, start+len(group.y))
            start += len(group.y)
            i, j = np.triu_indices(len(ids), 1)
            a, b = group.y[i], group.y[j]
            win, loss = a*(1-b), b*(1-a)
            ok = (win+loss) > 0
            if ok.any():
                mass = (win+loss)[ok]
                comparisons.append((main_x[ids[i[ok]]] - main_x[ids[j[ok]]],
                                    win[ok]/mass, group.weight*mass/mass.sum()))
        if comparisons:
            cols, labels, weights = zip(*comparisons, strict=True)
            x = np.vstack([x, *cols])
            y = np.concatenate([y, *labels])
            extra = np.concatenate(weights)
            w = np.concatenate([w, extra*(comparison_weight/extra.sum())])

    def loss(beta):
        v = x @ beta
        obj = w @ (np.logaddexp(0., v)-y*v) + .5*penalty*(beta[:-1] @ beta[:-1])
        grad = x.T @ (w*(expit(v)-y))
        grad[:-1] += penalty*beta[:-1]
        return obj, grad

    return _optimize(names, center, scale, loss)


def conditional(groups, penalty):
    """Multinomial cross-entropy with observed mass-power shares as soft labels."""
    center, scale, z = _standardize(groups)
    y = np.concatenate([g.y for g in groups])
    lengths = np.array([len(g.y) for g in groups])
    starts = lengths.cumsum()-lengths
    w = np.repeat([g.weight for g in groups], lengths)
    w /= sum(g.weight for g in groups)

    def loss(beta):
        logits = z @ beta
        scores = logits - np.repeat(np.maximum.reduceat(logits, starts), lengths)
        normalizer = np.repeat(np.add.reduceat(np.exp(scores), starts), lengths)
        obj = (w*y) @ (np.log(normalizer)-scores) + .5*penalty*(beta @ beta)
        grad = z.T @ (w*(np.exp(scores)/normalizer-y)) + penalty*beta
        return obj, grad

    return _optimize(BLOCK, center, scale, loss, intercept=False)


def fit(records, *, penalty=.03, comparison_weight=1.):
    if not records or penalty <= 0 or comparison_weight < 0:
        raise ValueError("Invalid training set or regularization")
    groups = {k: [g for r in records for g in r[k]] for k in records[0]}
    return dict(format=FORMAT, penalty=penalty, comparison_weight=comparison_weight,
                cell=binary(groups["cell"], CELL, penalty, comparison_weight),
                modes=binary(groups["modes"], SET, penalty, comparison_weight),
                duplicate=binary(groups["duplicate"], OVERLAP, penalty, 0),
                power=conditional(groups["power"], penalty))


def scores(model, records):
    """Metrics averaged first within parent and then over parents with support."""
    result = defaultdict(list)
    for record in records:
        per = defaultdict(list)
        for name, groups in record.items():
            for g in groups:
                v = predict(model[name], g.x)
                if name == "power":
                    per["power_ce"].append(-g.y @ np.log(softmax(v)))
                    per["power_deepest"].append(g.y[g.x[:, 0].argmax()])
                    per["power_best"].append(g.y[v.argmax()])
                    continue
                per[name+"_bce"].append(np.mean(np.logaddexp(0., v)-g.y*v))
                per[name+"_brier"].append(np.mean((expit(v)-g.y)**2))
                if name == "duplicate":
                    continue
                if np.ptp(g.y) > 0:
                    i, j = np.where(g.y[:, None] > g.y[None])
                    per[name+"_order"].append(np.mean((v[i] > v[j])+.5*(v[i] == v[j])))
                    per[name+"_uniform"].append(g.y.mean())
                    depth = g.x[:, CELL.index("deepest_relative") if name == "cell" else SET.index("best_depth")]
                    per[name+"_top"].append(g.y[v == v.max()].mean())
                    per[name+"_depth"].append(g.y[depth == depth.max()].mean())
        for name, values in per.items():
            result[name].append(float(np.mean(values)))
    return {k: dict(mean=float(np.mean(v)), parents=len(v)) for k, v in result.items()}
