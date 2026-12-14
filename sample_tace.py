"""Compatibility entry for the recursive worker, which freezes this file and pusher_model only.

The worker requests diverse=True and relies on the original primary-only compact
schedule and result schema. All general sampling uses the integrated selector.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from pusher_model.inference import load_snapshot_flow as load_snapshot_flow
from pusher_model.joint_flow import JointFlow
from pusher_model.mode_schedule import folded_modes, mode_schedule
from pusher_model.saddle_modes import prepare_mode_cell, read_mode_catalog as read_mode_catalog
from pusher_model.training_data import _verified as _verified


@torch.inference_mode()
def _compact_worker(model, parent, catalog, count, seed, max_sites):
    """Draw in fixed mode order with one shared context per distinct generation cell and mode set."""
    schedule = mode_schedule(catalog, count=count, max_sites=max_sites)
    if not schedule:
        raise ValueError("No unstable mode fits the requested site budget")
    if isinstance(model, JointFlow) and model.folded:
        schedule = [tuple(folded_modes(catalog, ids, max_sites)) for ids in schedule]
    device = next(model.velocity.parameters()).device
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    cache = {}
    results = []
    for ids in schedule:
        if ids not in cache:
            cell = prepare_mode_cell(parent, catalog, mode_indices=ids, max_sites=max_sites)
            context = model.encode(model.prepare_batch([cell]).to(device), [cell])
            cache[ids] = cell, context
        cell, context = cache[ids]
        start, amplitudes = model.sample_source(context, [cell], gen, rng)
        work = dict(network_evaluations=0)
        if isinstance(model, JointFlow):
            coefficients = {}
            final = model.integrate(context, start, work=work, coefficients=coefficients)
            work["joint_coefficients_angstrom"] = {
                name: value[0].tolist() for name, value in coefficients.items()
            }
            work["coefficient_basis"] = context.joint["basis"][0].tolist()
        else:
            final = model.integrate(context, start, work=work)
        frac = model.fractional(context, final)
        if not torch.isfinite(frac).all():
            raise FloatingPointError("Nonfinite generated coordinates")
        geometry = dict(cell.conditioning["geometry"], fractional_coordinates=frac.tolist())
        results.append(dict(geometry=geometry, selection=cell.selection, **work,
                            signed_amplitudes_angstrom=amplitudes[0].tolist(),
                            source_cartesian_angstrom=start.tolist(),
                            final_cartesian_angstrom=final.tolist(), daughter_phonon_status="unassessed"))
    return results


def sample(model, parent, catalog, *, count=4, seed=13, max_sites=48, diverse=None,
           strategy=None, selector=None):
    if diverse is not None and strategy is not None:
        raise ValueError("Use either diverse or strategy")
    if diverse:
        return _compact_worker(model, parent, catalog, count, seed, max_sites)
    from pusher_selector.sample import sample as selected
    if diverse is False or (strategy is None and not isinstance(model, JointFlow)):
        strategy = "deterministic"
    return selected(model, selector, parent, catalog, count=count, seed=seed, max_sites=max_sites,
                    strategy=strategy)


if __name__ == "__main__":
    from pusher_selector.sample import main
    main()
