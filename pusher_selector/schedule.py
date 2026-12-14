"""Prepare a parent-only schedule for either frozen coefficient model."""
from dataclasses import dataclass, replace

import numpy as np

from pusher_model.mode_schedule import folded_modes, mode_schedule, select_modes
from pusher_model.saddle_modes import ModeCatalog, generation_matrix, prepare_mode_cell

from .catalog import inference_catalog
from .policy import Draw, Policy
from .space import index

STRATEGIES = ("portfolio", "learned", "deterministic", "softest", "compact", "unlearned", "independent",
              "primary8", "cells", "modes", "complete")
RULES = ("deterministic", "softest", "compact", "unlearned")
# Fixed by experiments/cell_final/decide.py. The explicit research schedules
# and their random streams remain available for reproducing earlier work.
DEFAULT_STRATEGY = "portfolio"


def resolve_strategy(strategy=None, reference_draws=None):
    """An explicit reference budget opts into the separate portfolio experiment."""
    if strategy is None:
        return DEFAULT_STRATEGY if reference_draws is None else "portfolio"
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy}")
    if reference_draws is not None and strategy != "portfolio":
        raise ValueError("The budget comparison requires the portfolio strategy")
    return strategy


@dataclass
class Schedule:
    primary: ModeCatalog
    catalog: ModeCatalog
    draws: list[Draw]
    max_sites: int
    folded: bool
    budget: dict | None = None

    def cell(self, parent, draw):
        # Preserve the original metadata byte-for-byte on primary-only draws.
        cat = self.primary if max(draw.ids) < len(self.primary.modes) else self.catalog
        cell = prepare_mode_cell(parent, cat, mode_indices=draw.ids, max_sites=self.max_sites)
        if tuple(np.ravel(cell.selection["generation_matrix"])) != draw.key:
            raise ValueError("Selector and coefficient flow disagree on the cell")
        if self.folded and folded_modes(self.catalog, draw.ids, self.max_sites) != list(draw.ids):
            raise ValueError("Incomplete folded eigenspace set")
        return cell


def _fixed_cell(policy, first, count, seed):
    """Keep the default cell. Only the within-cell choice can change."""
    if not first:
        raise ValueError("No default mode fits the requested site budget")
    history = policy.sample(1, seed, first=first)
    key = history[0].key
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    for _ in range(1, count):
        choices, probs = policy.mode_probabilities(key, history)
        i = rng.choice(len(probs), p=probs)
        history.append(Draw(key, choices[i], 1., float(probs[i])))
    return history


def _deepest_spanning(policy, draw):
    """Rank feasible sets lexicographically from the deepest instability."""
    if draw.default or policy.folded:
        return draw
    folded = policy.cells[policy.by_key[draw.key]].folded
    choices = policy.space.subsets(draw.key, folded)
    best = max(choices, key=lambda ids: tuple(sorted(policy.space.depth[list(ids)], reverse=True)))
    return Draw(draw.key, best, draw.cell_probability, 1.)


def _rule_ids(catalog, strategy, count, max_sites):
    if strategy == "compact":
        return mode_schedule(catalog, count, max_sites)
    first = tuple(select_modes(catalog, max_sites))
    if strategy == "softest":
        first = first[:1]
    return [first] * count if first else []


def budget_choice(sizes, reference_draws):
    """Choose between a longer portfolio, its initial batch and the default."""
    if (isinstance(reference_draws, (bool, np.bool_)) or not isinstance(reference_draws, (int, np.integer))
            or not 2 <= reference_draws <= len(sizes)):
        raise ValueError("Expected at least two reference draws and at most the full draw count")
    n = int(sizes[0])
    for count in (len(sizes), reference_draws):
        if (sum(sizes[:count]) <= reference_draws*n
                and sum(m*m for m in sizes[:count]) <= reference_draws*n*n):
            return "portfolio", count
    return "deterministic", reference_draws


def schedule(selector, parent, catalog, *, count=4, seed=13, folded=False, max_sites=48,
             strategy=None, temperature=1., diversity=1., reference_draws=None):
    """Return choices and their catalog. No target or archive metadata enter sampling."""
    strategy = resolve_strategy(strategy, reference_draws)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < lower
           for v, lower in ((max_sites, 1), (count, 1), (seed, 0))):
        raise ValueError("Expected a positive site cap and count and a nonnegative seed")
    if len(catalog.species) > max_sites:
        raise ValueError("Site budget is smaller than the parent")
    if selector is None and strategy not in RULES:
        raise ValueError(f"{strategy} needs a fitted selector")
    if strategy in ("deterministic", "softest", "compact"):
        primary = catalog
        ids = _rule_ids(catalog, strategy, count, max_sites)
        if not ids and parent.get("ifc_graph") is not None:
            # No archived instability fits. Try the same rule on the extra
            # periods resolved from the parent, keeping the hard site cap.
            catalog = inference_catalog(parent, primary, max_sites)
            ids = _rule_ids(catalog, strategy, count, max_sites)
        if not ids:
            raise ValueError("No unstable mode fits the requested site budget")
        draws = []
        for choice in ids:
            chosen = tuple(folded_modes(catalog, choice, max_sites)) if folded else choice
            key = tuple(map(int, generation_matrix(catalog, chosen, max_sites=max_sites).flat))
            draws.append(Draw(key, chosen, 1., 1., default=strategy == "deterministic"))
        return Schedule(primary, catalog, draws, max_sites, folded)

    use_first = (strategy == "modes"
                 or (count > 1 and strategy in ("portfolio", "unlearned", "primary8", "cells", "complete")))
    first = tuple(select_modes(catalog, max_sites)) if use_first else ()
    extended = catalog if strategy == "primary8" else inference_catalog(parent, catalog, max_sites)
    law = Policy.from_catalog(selector, extended, max_sites=max_sites, folded=folded, temperature=temperature,
                              diversity=0. if strategy == "independent" else diversity,
                              unlearned=strategy == "unlearned", complete=strategy == "complete")
    if strategy == "modes":
        draws = _fixed_cell(law, first, count, seed)
    else:
        draws = law.sample(count, seed, first=first)
        if strategy == "cells":
            # Cell logits depend on earlier cells alone, so replacement preserves the full cell sequence.
            draws = [_deepest_spanning(law, d) for d in draws]
    plan = Schedule(catalog, extended, draws, max_sites, folded)
    if reference_draws is None:
        return plan
    if not draws[0].default:
        raise ValueError("A reference budget requires a feasible deterministic choice and at least two draws")
    sizes = [len(catalog.species)*index(d.key) for d in draws]
    method, length = budget_choice(sizes, reference_draws)
    chosen = draws[:length] if method == "portfolio" else [draws[0]] * length
    budget = dict(proposed_sites=sizes, reference_draws=int(reference_draws), chosen_strategy=method,
                  chosen_draws=int(length), max_total_sites=int(reference_draws)*sizes[0],
                  max_total_squared_sites=int(reference_draws)*sizes[0]**2,
                  probability_scope="proposal before budget decision")
    return replace(plan, draws=chosen, budget=budget)
