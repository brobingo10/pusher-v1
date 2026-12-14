"""Spend spare sites on additional native-cell attempts under two parent-specific limits."""
from itertools import islice
from numbers import Integral

from .sample import proposals
from .schedule import budget_choice, schedule
from .space import index


def allocation(sizes):
    """Indices into two paired four-draw streams. No proposal outcomes enter."""
    if len(sizes) != 4 or any(not isinstance(x, Integral) or isinstance(x, bool) or x < 1 for x in sizes):
        raise ValueError("Expected the four positive portfolio site counts")
    sizes = list(map(int, sizes))
    if budget_choice(sizes, 4)[0] == "deterministic":
        return [("deterministic", j) for j in range(4)]
    n = sizes[0]
    extra = min((4*n-sum(sizes))//n, (4*n*n-sum(x*x for x in sizes))//(n*n))
    return [("portfolio", j) for j in range(4)] + [("deterministic", j+1) for j in range(extra)]


def sample(model, selector, parent, catalog, *, seed=13, max_sites=48, controls=False):
    """Generate four to six proposals, with the same source stream for each prefix.

    The native stream restarts at the common first draw. A reset matters because
    the coefficient flow consumes a different number of variates in each cell.
    The returned probabilities refer to the underlying schedules before capping.
    """
    settings = dict(seed=seed, count=4, max_sites=max_sites, folded=model.folded)
    portfolio = schedule(selector, parent, catalog, **settings, strategy="portfolio")
    if not portfolio.draws[0].default:
        raise ValueError("No native anchor is available to set the reference budget")
    sizes = [len(catalog.species)*index(d.key) for d in portfolio.draws]
    slots = allocation(sizes)
    streams = {}
    for strategy in ("portfolio", "deterministic"):
        length = max((j+1 for name, j in slots if name == strategy), default=0)
        if length:
            plan = portfolio if strategy == "portfolio" else schedule(
                selector, parent, catalog, **settings, strategy=strategy)
            streams[strategy] = list(islice(proposals(model, parent, plan, seed, controls=controls), length))
    if len(streams) == 2:
        for key in ("parent", "selection", "geometry", "seed"):
            if streams["portfolio"][0][key] != streams["deterministic"][0][key]:
                raise ValueError("The native and portfolio sources do not share the initial draw")
    return [dict(streams[name][j], strategy=name, stream_draw=j, proposed_sites=sizes,
                 probability_scope="proposal before budget decision") for name, j in slots]
