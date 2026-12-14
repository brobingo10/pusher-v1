"""Secondary diagnostics and controls from the cell and coefficient studies."""

from collections import defaultdict

import numpy as np
import torch
from ase.geometry import find_mic
from scipy.optimize import linear_sum_assignment

from pusher_selector.policy import Policy
from pusher_selector.schedule import budget_choice


def bottleneck(distance):
    """Smallest maximum distance among all bijections, via perfect matching."""
    if (
        distance.ndim != 2
        or distance.shape[0] != distance.shape[1]
        or not distance.size
        or not np.isfinite(distance).all()
    ):
        raise ValueError("Expected a finite, nonempty square distance matrix")
    lo = max(distance.min(axis=0).max(), distance.min(axis=1).max())
    possible = np.unique(distance[distance >= lo])
    left, right = 0, len(possible) - 1
    while left < right:
        mid = (left + right) // 2
        blocked = distance > possible[mid]
        if blocked[linear_sum_assignment(blocked)].any():
            left = mid + 1
        else:
            right = mid
    return float(possible[left])


def subgroup(generators, order):
    """Enumerate translations of a probe lattice modulo a daughter lattice."""
    zero = (0, 0, 0)
    seen, queue = {zero}, [zero]
    while queue:
        shift = queue.pop()
        for vector in generators.T:
            nxt = tuple((vector + shift) % order)
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    if order % len(seen) != 0:
        raise ValueError("Invalid quotient of translation lattices")
    # An inverse translation has exactly the same bottleneck.
    return [v for v in seen if v != zero and v <= tuple(-np.asarray(v) % order)]


class Translations:
    """Translations that the relaxed point set would need for a proposed cell."""

    def __init__(self, parent, daughter, matrix):
        h = np.asarray(matrix)
        self.lattice = np.asarray(daughter["lattice_columns_angstrom"]).T
        self.order = round(np.linalg.det(h))
        if (
            self.order < 1
            or h.dtype.kind not in "iu"
            or not np.allclose(
                np.asarray(parent["lattice_columns_angstrom"]) @ h, self.lattice.T, atol=1.0e-8, rtol=0
            )
            or sorted(daughter["species"]) != sorted(parent["species"] * self.order)
        ):
            raise ValueError("Daughter is not in the recorded parent embedding")
        self.adj = np.rint(self.order * np.linalg.inv(h)).astype(int)
        species = np.asarray(daughter["species"])
        points = np.asarray(daughter["fractional_coordinates"])
        self.differences = []
        for element in np.unique(species):
            x = points[species == element]
            self.differences.append(x[:, None, :] - x[None, :, :])
        self.cache = {}

    def mismatch(self, shift):
        if shift not in self.cache:
            distances = []
            for diff in self.differences:
                vectors = (diff.reshape(-1, 3) + np.asarray(shift) / self.order) @ self.lattice
                lengths = find_mic(vectors, self.lattice, pbc=True)[1]
                distances.append(bottleneck(lengths.reshape(diff.shape[:2])))
            self.cache[shift] = max(distances)
        return self.cache[shift]

    def error(self, matrix, rotations):
        """Min over rotations, max over translations, min over species-preserving matches."""
        generators = self.adj @ np.asarray(rotations) @ np.reshape(matrix, (3, 3))
        best = float("inf")
        for basis in generators:
            needed = subgroup(basis, self.order)
            best = min(best, max(map(self.mismatch, needed), default=0.0))
            if best == 0.0:
                break
        return best


def supported(f, policy):
    """Probability mass of an actual one-draw policy on observed cells and sets."""
    logged = defaultdict(dict)
    for t in f.trials:
        logged[f.space.key(t["ids"])][t["ids"]] = True
    prefix = policy.sample(1, 0, first=f.baseline) if f.baseline else []
    prior = Policy(
        policy.model,
        f.space,
        unlearned=True,
        max_sites=policy.max_sites,
        folded=policy.folded,
        temperature=policy.temperature,
        diversity=policy.diversity,
        complete=policy.complete,
    )
    if prior.by_key != policy.by_key:
        raise ValueError("The ablation must have the same cell support")
    result = {}
    for name, history in (("initial", []), ("after_default", prefix)):
        p = policy.cell_probabilities(history)
        base = prior.cell_probabilities(history)
        cell_mass = set_mass = joint_tv = mode_tv = 0.0
        for key, idx in policy.by_key.items():
            value = p[idx]
            options, probs = policy.mode_probabilities(key, history)
            same, control = prior.mode_probabilities(key, history)
            if options != same:
                raise ValueError("The ablation must have the same mode support")
            joint_tv += 0.5 * np.abs(value * probs - base[idx] * control).sum()
            mode_tv += 0.5 * value * np.abs(probs - control).sum()
            if key in logged:
                cell_mass += value
                set_mass += value * sum(
                    q for option, q in zip(options, probs, strict=True) if option in logged[key]
                )
        cell_tv = 0.5 * np.abs(p - base).sum()
        if not cell_tv - 1.0e-9 <= joint_tv <= min(1.0, cell_tv + mode_tv) + 1.0e-9:
            raise ValueError("Inconsistent total variation of the joint law")
        result[name] = dict(
            cell=float(cell_mass),
            set=float(set_mass),
            cell_tv=float(cell_tv),
            mode_tv=float(mode_tv),
            joint_tv=float(joint_tv),
            effective_cells=float(1 / (p @ p)),
        )
    return {"parent": f.pid, "cells": len(policy.cells), "logged_cells": len(logged), **result}


def supplement(records, starts):
    """Use only proposed site counts to choose an already-audited schedule."""
    decisions = []
    for key, methods in records.items():
        for name in list(methods):
            if not name.startswith("six-"):
                continue
            suffix = name.removeprefix("six-")
            default, first = "deterministic-" + suffix, "portfolio-" + suffix
            if default not in methods or first not in methods:
                continue
            data = starts[key]
            if data[first] != data[name][:4] or data[first][0] != data[default][0]:
                raise ValueError(f"Starts differ between paired plans for {key} and {suffix}")
            sizes = [len(r["parent"]["species"]) for r in data[name]]
            chosen, length = budget_choice(sizes, 4)
            take = name if length == 6 else chosen + "-" + suffix
            row = methods[take]
            actual = [len(r["parent"]["species"]) for r in data[take]]
            if (
                sum(actual) != row["sites"]
                or sum(actual) > 4 * sizes[0]
                or sum(i * i for i in actual) > 4 * sizes[0] ** 2
            ):
                raise ValueError("Budget mismatch")
            methods["budget-" + suffix] = row
            decisions.append(
                {
                    "cohort": key[0],
                    "seed": key[1],
                    "parent": key[2],
                    "generator": suffix,
                    "used": take,
                    "draws": length,
                    "sites": sum(actual),
                    "reference_sites": 4 * sizes[0],
                    "squared_sites": sum(i * i for i in actual),
                    "reference_squared_sites": 4 * sizes[0] ** 2,
                }
            )
    return decisions


def recombine(coeff, groups, seed):
    """Use a different donor for each mode within a draw, every donor once per mode."""
    n = len(coeff)
    k = len(groups)
    if k > n or not torch.all(groups.sum(0) == 1):
        raise ValueError("Require one contiguous crystal, no padding, and at least one draw per mode")
    rng = np.random.default_rng(seed)
    cycle = rng.permutation(n)
    shifts = np.r_[0, rng.permutation(np.arange(1, n))[: k - 1]]
    donors = np.zeros((n, k), dtype=int)
    shuffled = torch.empty_like(coeff)
    for j, (group, shift) in enumerate(zip(groups.bool(), shifts, strict=True)):
        donors[cycle, j] = np.roll(cycle, int(shift))
        shuffled[:, group] = coeff[donors[:, j]][:, group]
    return shuffled, donors
