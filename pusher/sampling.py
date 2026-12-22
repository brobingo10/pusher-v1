"""One history-dependent schedule per parent and one random stream per proposal ensemble."""

from pusher_model.inference import flow_numerics
from pusher_selector.sample import proposals
from pusher_selector.schedule import schedule

from . import lowk
from .progress import track
from .runtime import native_backend


def sample(session, parent, catalog, seed, *, budget=None):
    cfg = session.config
    if budget is None:
        budget = session.budget(parent)
    max_sites = budget["max_sites"]
    if max_sites < len(catalog.species):
        reason = f"Site budget of {max_sites} is smaller than the {len(catalog.species)}-site parent"
        if budget.get("limiting_factor") in ("VRAM", "RAM"):
            reason += f" (insufficient {budget['limiting_factor']})"
        return [], reason
    with native_backend(), flow_numerics(session.device):
        model = None if cfg.generator == "lowk" else session.model
        try:
            plan = schedule(
                session.selector[0],
                parent,
                catalog,
                count=cfg.samples,
                seed=seed,
                folded=getattr(model, "folded", False),
                max_sites=max_sites,
                strategy=session.strategy,
                temperature=cfg.temperature,
                diversity=cfg.diversity,
            )
        except ValueError as error:
            if "site budget" in str(error).lower() or "no unstable eigenspaces" in str(error).lower():
                return [], str(error)
            raise
        if cfg.generator == "lowk":
            stream = lowk.proposals(parent, plan, seed, session.device)
        else:
            stream = proposals(model, parent, plan, seed, controls=cfg.generator != "flow")
        draws = list(track(stream, "Proposing soft-mode displacements", total=len(plan.draws)))
    if cfg.generator in ("fixed", "source"):
        for draw in draws:
            draw["geometry"] = draw[cfg.generator]
            del draw["source"], draw["fixed"]
    return draws, None
