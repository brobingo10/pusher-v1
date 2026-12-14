"""Sample compatible cells, then propose structures with a frozen Pusher coefficient flow."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from ase import Atoms
from ase.io import write

from pusher_model.cli import positive_int, runtime
from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.inference import flow_numerics, load_snapshot_flow
from pusher_model.joint_flow import JOINT_SETTINGS, JointFlow
from pusher_model.mode_projection import project_mode_displacements
from pusher_model.saddle_modes import read_mode_catalog
from pusher_model.tace_encoder import TACE_SHA256

from .dataset import checked_json
from .policy import load_model
from .schedule import DEFAULT_STRATEGY, RULES, STRATEGIES, resolve_strategy, schedule

DEFAULT = Path(__file__).resolve().parents[1] / "pusher_model/weights"


def load_selector(strategy, path=None):
    """Load fitted heads only for strategies that consume them."""
    if strategy in RULES and (strategy != "unlearned" or path is None):
        return None, None
    path = DEFAULT / "pusher-selector.json" if path is None else Path(path)
    return load_model(path), sha256(path.read_bytes()).hexdigest()


def screened_parent(folder):
    protocol = json.loads((folder / "protocol.json").read_bytes())
    screen = json.loads((folder / "screen.json").read_bytes())
    if protocol["checkpoint_sha256"] != TACE_SHA256 or screen["decision"] != "qualified":
        raise ValueError("Expected a qualified TACE saddle")
    parent = checked_json(folder / "parent.json", screen["condition_sha256"])
    catalog = read_mode_catalog(folder / "spectrum.npz", parent["geometry"],
                                expected_sha256=screen["spectrum_sha256"])
    return parent, catalog, screen


def fixed(context, source):
    """Matched 0.10 Å soft projection with the same transverse damping."""
    parallel = project_mode_displacements(source, context.mode_factors, context.site_counts)
    rms = parallel.square().sum(-1).mean().sqrt()
    if not rms > 1.e-8:
        raise ValueError("Unresolved projection direction")
    steps = FLOW_SETTINGS["steps"]
    decay = (1-JOINT_SETTINGS["orthogonal_decay"]/steps)**steps
    return context.centered(parallel * (.10/rms) + decay*(source-parallel))


def _geometry(model, context, field, parent):
    frac = model.fractional(context, field)
    if not ((frac >= 0) & (frac < 1)).all():
        raise FloatingPointError("Invalid generated coordinates")
    return dict(parent, fractional_coordinates=frac.tolist())


def _probability(draw):
    return dict(default=draw.default, cell=draw.cell_probability, given_cell=draw.given_cell_probability,
                joint=draw.probability)


def selections(parent, plan):
    """Export exact parent mappings without loading a neural coefficient model."""
    for draw in plan.draws:
        cell = plan.cell(dict(parent, ifc_graph=None), draw)
        yield dict(parent=cell.conditioning["geometry"], selection=cell.selection, probability=_probability(draw))


@torch.inference_mode()
def proposals(model, parent, plan, seed, *, controls=False):
    """Generate once per scheduled draw. Cache encodings by the actual mode set."""
    joint = isinstance(model, JointFlow)
    if (joint and bool(model.folded) != plan.folded) or (not joint and (plan.folded or controls)):
        raise ValueError("Use the joint/folded checkpoint corresponding to this schedule")
    device = next(model.velocity.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = {}
    for draw in plan.draws:
        fresh = draw.ids not in cache
        if fresh:
            cell = plan.cell(parent, draw)
            context = model.encode(model.prepare_batch([cell]).to(device), [cell])
            cache[draw.ids] = cell, context
        cell, ctx = cache[draw.ids]
        base = cell.conditioning["geometry"]
        source, amplitudes = model.sample_source(ctx, [cell], gen, rng)
        work = {"parent_encoder_evaluations": int(fresh)}
        coeff = {}
        if joint:
            field = model.integrate(ctx, source, work=work, coefficients=coeff)
        else:
            work["network_evaluations"] = 0
            field = model.integrate(ctx, source, work=work)
        result = dict(parent=base, selection=cell.selection, seed=seed, probability=_probability(draw),
                      geometry=_geometry(model, ctx, field, base), daughter_phonon_status="unassessed", **work)
        if controls:
            result["fixed"] = _geometry(model, ctx, fixed(ctx, source), base)
            result["source"] = _geometry(model, ctx, source, base)
        else:
            if joint:
                result.update(joint_coefficients_angstrom={k: v[0].tolist() for k, v in coeff.items()},
                              coefficient_basis=ctx.joint["basis"][0].tolist())
            result.update(signed_amplitudes_angstrom=amplitudes[0].tolist(),
                          source_cartesian_angstrom=source.tolist(), final_cartesian_angstrom=field.tolist())
        yield result


def sample(model, selector, parent, catalog, *, count=4, seed=13, max_sites=48,
           strategy=None, temperature=1., diversity=1., reference_draws=None):
    strategy = resolve_strategy(strategy, reference_draws)
    if selector is None:
        selector, _ = load_selector(strategy)
    plan = schedule(selector, parent, catalog, count=count, seed=seed, max_sites=max_sites,
                    folded=getattr(model, "folded", False), strategy=strategy, temperature=temperature, diversity=diversity,
                    reference_draws=reference_draws)
    return list(proposals(model, parent, plan, seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--selector", type=Path, help="Override the shipped selector parameters")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT / "pusher-tace-joint.pt")
    parser.add_argument("--select-only", choices=("joint", "folded"),
                        help="Write the cell mappings and probabilities without loading either flow")
    parser.add_argument("--tace", type=Path, default=Path(os.getenv("TACE_CHECKPOINT", "models/TACE-OAM-L.pt")))
    parser.add_argument("--samples", type=positive_int, default=4)
    parser.add_argument("--reference-draws", type=positive_int,
                        help="Bound portfolio sites and squared sites by this many deterministic draws")
    parser.add_argument("--max-sites", type=positive_int, default=48)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--diverse", dest="strategy", action="store_const", const="compact")
    group.add_argument("--strategy", choices=STRATEGIES,
                        help=f"Cell and mode schedule (default {DEFAULT_STRATEGY})")
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--diversity", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.out.exists():
        parser.error("Use a nonnegative seed and a fresh output directory")
    parent, catalog, screen = screened_parent(args.parent)
    device = runtime(args)
    if not args.select_only:
        with flow_numerics(device):
            model = load_snapshot_flow(args.checkpoint, args.tace, device)
        if args.strategy is None and not isinstance(model, JointFlow):
            args.strategy = "deterministic"
    args.strategy = resolve_strategy(args.strategy, args.reference_draws)
    selector, selector_sha = load_selector(args.strategy, args.selector)
    report = dict(parent=args.parent.name, condition_sha256=screen["condition_sha256"],
                  spectrum_sha256=screen["spectrum_sha256"], selector_sha256=selector_sha,
                  strategy=args.strategy, max_sites=args.max_sites, seed=args.seed, temperature=args.temperature,
                  diversity=args.diversity, requested_samples=args.samples, reference_draws=args.reference_draws)
    options = dict(count=args.samples, seed=args.seed, max_sites=args.max_sites, strategy=args.strategy,
                   temperature=args.temperature, diversity=args.diversity, reference_draws=args.reference_draws)
    if args.select_only:
        plan = schedule(selector, parent, catalog, folded=args.select_only == "folded", **options)
        report.update(folded=plan.folded, budget=plan.budget, draws=list(selections(parent, plan)))
        args.out.mkdir(parents=True)
        (args.out / "selections.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(f"Saved {len(plan.draws)} selections to {args.out}")
        return
    with flow_numerics(device):
        plan = schedule(selector, parent, catalog, folded=getattr(model, "folded", False), **options)
        draws = list(proposals(model, parent, plan, args.seed))
    args.out.mkdir(parents=True)
    for i, draw in enumerate(draws, start=1):
        g = draw["geometry"]
        atoms = Atoms(g["species"], cell=np.asarray(g["lattice_columns_angstrom"]).T,
                      scaled_positions=g["fractional_coordinates"], pbc=True)
        draw["cif"] = f"draw-{i:03d}.cif"
        write(args.out / draw["cif"], atoms)
    report.update(checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(), device=str(device),
                  folded=plan.folded, budget=plan.budget, draws=draws)
    (args.out / "draws.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"Saved {len(draws)} unrelaxed proposals to {args.out}")


if __name__ == "__main__":
    main()
