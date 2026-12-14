"""A normalized distribution on admissible (cell, eigenspace set) pairs."""
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .features import BLOCK, CELL, OVERLAP, SET, describe, overlap, selection_features
from .fit import FORMAT, predict
from .space import Space, index


# Selected on training folds. The unlearned rule uses just span, cost,
# index and repulsion. It needs no fitted parameters or checkpoint file.
SAMPLING = dict(cell_scale=4., mode_scale=2., power_weight=1., span=4.,
                cost=2., index=1., repulsion=3.)


@dataclass(frozen=True)
class Draw:
    key: tuple
    ids: tuple
    cell_probability: float
    given_cell_probability: float
    default: bool = False

    @property
    def probability(self):
        return self.cell_probability * self.given_cell_probability


def load_model(path):
    model = json.loads(Path(path).read_bytes())
    if model.get("format") != FORMAT:
        raise ValueError("Incompatible selector checkpoint")
    for k, spec in (("cell", CELL), ("modes", SET), ("power", BLOCK), ("duplicate", OVERLAP)):
        head = model[k]
        if (head["features"] != list(spec) or not np.isfinite(head["intercept"])
                or any(np.shape(head[f]) != (len(spec),) or not np.isfinite(head[f]).all()
                       for f in ("center", "scale", "coef"))
                or min(head["scale"]) <= 0):
            raise ValueError(f"Invalid selector head {k}")
    sampling = model["sampling"]
    names = {"cost", "index", "span", "repulsion", "power_weight", "mode_scale", "cell_scale"}
    if set(sampling) != names or not all(np.isfinite(v) and v >= 0 for v in sampling.values()):
        raise ValueError("Invalid selector sampling parameters")
    return model


def mode_scores(model, space, cell, choices):
    # Bound dense scratch space for an exhaustive set of triples.
    scores = np.concatenate([predict(model["modes"], selection_features(space, cell, choices[i:i+8192]))
                             for i in range(0, len(choices), 8192)])
    power = softmax(predict(model["power"], cell.blocks))
    share = dict(zip(cell.folded, power, strict=True))
    coverage = np.array([sum(share[i] for i in c) for c in choices])
    return scores, coverage


def log_counts(keys):
    counts = Counter(keys)
    return np.log([counts[k] for k in keys])


def novelty(model, space, cells, previous):
    """Log probability of avoiding a previously sampled basin conditional on hits."""
    x = np.asarray([overlap(space, c, previous) for c in cells])
    same = expit(predict(model["duplicate"], x))
    return np.log1p(-np.minimum(.98, same))


class Policy:
    """Parent-only sequential sampling. The two RNG streams leave cell draws paired."""

    def __init__(self, model, space, *, max_sites=48, folded=False, temperature=1.,
                 diversity=1., unlearned=False, complete=False):
        if (not np.isfinite([temperature, diversity]).all() or temperature <= 0 or diversity < 0):
            raise ValueError("Expected positive temperature and nonnegative diversity")
        self.model, self.space, self.folded = model, space, folded
        self.max_sites = max_sites
        self.diversity, self.temperature = diversity, temperature
        self.unlearned, self.complete = unlearned, complete
        self.cells = [describe(space, h, ids) for h, ids in space.cells(max_sites)]
        self.by_key = {cell.key: i for i, cell in enumerate(self.cells)}
        self.params = SAMPLING if unlearned and model is None else model["sampling"]
        orders = [index(c.key) for c in self.cells]
        # The number of available HNFs grows rapidly with the lattice index.
        # Give each index equal prior mass, then account for the cost of lifting it.
        sites = np.asarray(orders) * space.n
        span = np.array([c.x[CELL.index("span_relative")] for c in self.cells])
        self.cell_logits = (-log_counts(orders) - self.params["cost"]*np.log1p((sites/16.)**2)
                            - self.params["index"]*np.log(orders) + self.params["span"]*np.log(span))
        if not unlearned:
            values = predict(model["cell"], np.stack([c.x for c in self.cells]))
            self.cell_logits += self.params["cell_scale"]*values
        self.cell_logits /= temperature
        self._options = lru_cache(maxsize=64)(self._options)
        self._novelty = lru_cache(maxsize=32)(self._novelty)

    @classmethod
    def from_catalog(cls, model, catalog, **kwargs):
        return cls(model, Space.from_catalog(catalog), **kwargs)

    def _novelty(self, h):
        if self.unlearned:
            return np.array([-1. if c.key == h else 0. for c in self.cells])
        return novelty(self.model, self.space, self.cells, self.cells[self.by_key[h]])

    def cell_probabilities(self, history=()):
        logits = self.cell_logits.copy()
        if self.diversity:
            for draw in history:
                logits += self.params["repulsion"]*self.diversity*self._novelty(draw.key)
        return softmax(logits)

    def _options(self, h):
        c = self.cells[self.by_key[h]]
        if self.folded:
            return (c.folded,), np.zeros(1)
        choices = self.space.subsets(h, c.folded, complete=self.complete)
        logits = -log_counts([len(a) for a in choices])
        if not self.unlearned:
            scores, coverage = mode_scores(self.model, self.space, c, choices)
            logits += self.params["mode_scale"]*scores + self.params["power_weight"]*np.log(coverage)
        return tuple(choices), logits / self.temperature

    def mode_probabilities(self, h, history=()):
        choices, scores = self._options(h)
        logits = scores.copy()
        if self.diversity and len(choices) > 1:
            for draw in history:
                if draw.key == h:
                    previous = set(draw.ids)
                    penalty = [len(previous.intersection(a)) / len(previous.union(a)) for a in choices]
                    logits -= self.params["repulsion"]*self.diversity*np.asarray(penalty)
        return choices, softmax(logits)

    def distribution(self, history=()):
        """Enumerate the exact one-draw joint law, including history if requested."""
        for c, p in zip(self.cells, self.cell_probabilities(history), strict=True):
            choices, conditional = self.mode_probabilities(c.key, history)
            for ids, q in zip(choices, conditional, strict=True):
                yield Draw(c.key, ids, float(p), float(q))

    def sample(self, count, seed, *, first=()):
        """Optionally retain a specified selection as one of the paid draws."""
        if not isinstance(count, (int, np.integer)) or isinstance(count, (bool, np.bool_)) or count < 1:
            raise ValueError("Expected at least one draw")
        cell_rng, mode_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
        history = []
        if first:
            if (len(set(first)) != len(first) or len(first) > 3 or
                    any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or
                        i < 0 or i >= len(self.space.waves) for i in first)):
                raise ValueError("Invalid default eigenspace set")
            h = self.space.key(first)
            if h not in self.by_key:
                raise ValueError("Default selection is outside the site budget")
            ids = self.cells[self.by_key[h]].folded if self.folded else tuple(first)
            history.append(Draw(h, ids, 1., 1., default=True))
        for _ in range(count - len(history)):
            p = self.cell_probabilities(history)
            i = cell_rng.choice(len(p), p=p)
            h = self.cells[i].key
            choices, q = self.mode_probabilities(h, history)
            j = mode_rng.choice(len(q), p=q)
            history.append(Draw(h, choices[j], float(p[i]), float(q[j])))
        return history
