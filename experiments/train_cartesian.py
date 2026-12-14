"""Train the Pusher adapter and velocity field on a fixed TACE-OAM-L snapshot."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import batched
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from train_tace import save, write_json
from pusher_model.data import ParentGraph, make_parent
from pusher_model.flow_matching import FLOW_SETTINGS, FlowMatchingGenerator
from pusher_model.geometry import group_mean
from pusher_model.inference import (SPECIES_FLOW_FORMAT, TACE_FLOW_FORMAT, WEIGHTS_SHA256,
                                    flow_numerics, load_snapshot_flow, species_control)
from pusher_model.phonon_diffusion import condition_batch
from pusher_model.saddle_modes import MODE_FEATURES, SaddleModeCell
from pusher_model.tace_encoder import TACE_SHA256
from pusher_model.training_data import INDICES, open_snapshot


@dataclass
class Example:
    parent: str
    branch: str
    cell: SaddleModeCell
    graph: ParentGraph
    descriptors: torch.Tensor
    target: torch.Tensor
    weight: float


def family_weights(rows):
    """Equal total weight per parent, unit mean weight over the whole split."""
    counts = Counter(row["parent_id"] for row in rows)
    return {parent: len(rows) / (len(counts) * n) for parent, n in counts.items()}


@torch.no_grad()
def prepare(model, snapshot, split, device):
    """Cache frozen site descriptors. Recompute the trainable adapter at each step."""
    if any(p.requires_grad for p in model.backbone.parameters()):
        raise ValueError("Cached training requires a frozen representation")
    rows = snapshot.splits[split]
    weights = family_weights(rows)
    examples = []
    for items in batched(snapshot.pairs(split), 4):
        parents = [make_parent(c.conditioning, model.config.cutoff) for _, c, _ in items]
        if isinstance(model.backbone, torch.nn.Embedding):
            # Same inputs and validation code for the original Pusher checkpoint.
            graphs = torch.cat([g.species for g in parents]) - 1
        else:
            graphs = model.backbone.prepare(c.conditioning["geometry"] for _, c, _ in items)
        features = model.backbone(graphs.to(device)).cpu()
        if not torch.isfinite(features).all():
            raise FloatingPointError("Nonfinite site descriptors")
        parts = features.split([len(c.root_masses) for _, c, _ in items])
        for (row, cell, dx), graph, descriptors in zip(items, parents, parts, strict=True):
            examples.append(Example(row["parent_id"], row["branch"], cell, graph, descriptors,
                                    torch.from_numpy(dx).float(), weights[row["parent_id"]]))
        if len(examples) % 100 == 0 or len(examples) == len(rows):
            print(f"Encoded {len(examples)}/{len(rows)} {split} pairs", flush=True)
    return examples


def make_batch(model, items, device):
    cells = [e.cell for e in items]
    batch = condition_batch([e.graph for e in items], [c.spectrum for c in cells]).to(device)
    descriptors = torch.cat([e.descriptors for e in items]).to(device)
    context = model.encode_descriptors(batch, cells, descriptors)
    target = torch.cat([e.target for e in items]).to(device)
    weights = torch.tensor([e.weight for e in items], device=device)
    return context, cells, target, weights


def squared_error(context, residual):
    """Mean squared Cartesian vector norm per crystal, independent of site count."""
    return group_mean(residual.square().sum(1, keepdim=True), context.graph.node_batch,
                      len(context.site_counts)).squeeze(1)


def flow_loss(model, context, source, target, times):
    """Conditional flow matching on the linear internal Cartesian path."""
    t = times[context.graph.node_batch, None]
    state = torch.lerp(source, target, t)
    return squared_error(context, model.velocity(context, state, times) - (target - source))


def random_streams(seed, epoch, device):
    # Separate streams make the validation examples and epoch restarts reproducible.
    rng = np.random.default_rng([seed, epoch])
    generator = torch.Generator(device=device).manual_seed(int(rng.integers(2**63 - 1)))
    return rng, generator


def fit_epoch(model, examples, optimizer, args, epoch, device):
    model.train()
    rng, generator = random_streams(args.seed, epoch, device)
    total = torch.zeros((), device=device)
    for ids in batched(rng.permutation(len(examples)), args.batch_size):
        optimizer.zero_grad(set_to_none=True)
        context, cells, target, weights = make_batch(model, [examples[i] for i in ids], device)
        source, _ = model.sample_source(context, cells, generator, rng)
        times = torch.rand(len(cells), generator=generator, device=device)
        errors = flow_loss(model, context, source, target, times)
        # Optional relative loss limits the influence of long displacements. Keep
        # all reported train/validation errors in the original Cartesian units.
        objective = errors
        if args.relative:
            scale = FLOW_SETTINGS["velocity_scale_angstrom"]
            objective = errors / (1. + squared_error(context, target) / scale**2)
        loss = (objective * weights).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1., error_if_nonfinite=True)
        optimizer.step()
        total += (errors.detach() * weights).sum()
    return math.sqrt(total.item() / len(examples))


@torch.no_grad()
def validate(model, examples, args, device, *, endpoints=False):
    """Fixed source draws and stratified times for paired checkpoint comparisons."""
    model.eval()
    rng, generator = random_streams(args.seed, 0, device)
    totals = {}
    details = []
    for items in batched(examples, args.batch_size):
        context, cells, target, weights = make_batch(model, items, device)
        scores, prior, predictions = [], [], []
        for i in range(args.val_draws):
            source, _ = model.sample_source(context, cells, generator, rng)
            times = (i + torch.rand(len(cells), generator=generator, device=device)) / args.val_draws
            scores.append(flow_loss(model, context, source, target, times))
            if endpoints:
                prior.append(squared_error(context, source - target))
                predictions.append(squared_error(context, model.integrate(context, source) - target))
        metrics = {"velocity": torch.stack(scores).mean(0)}
        if endpoints:
            for name, draws in (("source", prior), ("endpoint", predictions)):
                errors = torch.stack(draws)
                metrics[name] = errors.mean(0)
                metrics[name + "_best"] = errors.amin(0)
            values = torch.stack(list(metrics.values()), 1).sqrt().cpu().tolist()
            details.extend(dict(parent_id=e.parent, branch=e.branch, **dict(zip(metrics, v, strict=True)))
                           for e, v in zip(items, values, strict=True))
        for key, values in metrics.items():
            totals[key] = totals.get(key, 0.) + (values * weights).sum()
    report = {k + "_rmse": math.sqrt(v.item() / len(examples)) for k, v in totals.items()}
    if not all(map(math.isfinite, report.values())):
        raise FloatingPointError("Nonfinite validation metric")
    return report, details


def run(args):
    start = time.monotonic()
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out.iterdir()):
        raise ValueError("Choose an empty run directory or use --resume")
    model = FlowMatchingGenerator.from_tace(args.tace)
    if args.species_control:
        # Keep *all* shared initial weights identical across architectures,
        # including the velocity network created after the differently sized adapters.
        control = species_control(model.config)
        for name in ("cell", "site", "pool"):
            getattr(control.adapter, name).load_state_dict(getattr(model.adapter, name).state_dict())
        control.velocity.load_state_dict(model.velocity.state_dict())
        model = control
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * .05)
    with open_snapshot(args.snapshot, args.index) as snapshot:
        plan = dict(data=snapshot.identity, adapter_config=asdict(model.config), flow_settings=FLOW_SETTINGS,
                    trainable_parameters=sum(p.numel() for p in params), optimizer="AdamW",
                    lr=args.lr, weight_decay=1e-4, schedule="cosine", epochs=args.epochs, seed=args.seed,
                    batch_size=args.batch_size, val_draws=args.val_draws, device=str(device),
                    torch_version=str(torch.__version__))
        if args.relative:
            plan["relative_loss_scale_angstrom"] = FLOW_SETTINGS["velocity_scale_angstrom"]
        if args.species_control:
            plan["species_checkpoint_sha256"] = WEIGHTS_SHA256
        print(json.dumps(plan, indent=2), flush=True)
        if args.resume:
            if json.loads((out / "plan.json").read_text()) != plan:
                raise ValueError("Run settings or snapshot differ from the saved training plan")
        else:
            write_json(out / "plan.json", plan)
        train = prepare(model, snapshot, "train", device)
        validation = prepare(model, snapshot, "validation", device)

    best, best_epoch, completed = math.inf, 0, 0
    if args.resume:
        last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        for name in ("adapter", "velocity"):
            getattr(model, name).load_state_dict(last["modules"][name])
        optimizer.load_state_dict(last["optimizer"])
        schedule.load_state_dict(last["schedule"])
        completed, best, best_epoch = last["epoch"], last["best"], last["best_epoch"]
        initial, history = last["initial"], last["history"]
    else:
        initial, _ = validate(model, validation, args, device, endpoints=True)
        history = []
        print("Initial validation", initial, flush=True)
    for epoch in range(completed + 1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_rmse = fit_epoch(model, train, optimizer, args, epoch, device)
        schedule.step()
        metrics, _ = validate(model, validation, args, device)
        score = metrics["velocity_rmse"]
        history.append(dict(epoch=epoch, lr=lr, train_rmse=train_rmse, validation_rmse=score))
        state = dict(format=SPECIES_FLOW_FORMAT if args.species_control else TACE_FLOW_FORMAT,
                     tace_sha256=TACE_SHA256, flow_settings=FLOW_SETTINGS,
                     adapter_config=asdict(model.config), mode_features=list(MODE_FEATURES), plan=plan,
                     epoch=epoch, validation_rmse=score,
                     modules={k: getattr(model, k).state_dict() for k in ("adapter", "velocity")})
        if score < best:
            best, best_epoch = score, epoch
            save(out / "best.pt", state)
        save(out / "last.pt", dict(state, optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                                  initial=initial, history=history, best_epoch=best_epoch, best=best))
        write_json(out / "history.json", history)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}  train {train_rmse:.5f}  validation {score:.5f}  "
                  f"best {best:.5f} at {best_epoch}  elapsed {time.monotonic()-start:.1f}s", flush=True)
    # Exercise the same on-disk checkpoint and loader used for inference.
    del model, optimizer, schedule, params
    restored = load_snapshot_flow(out / "best.pt", args.tace, device)
    final, details = validate(restored, validation, args, device, endpoints=True)
    if not math.isclose(final["velocity_rmse"], best, rel_tol=1e-5):
        raise RuntimeError("Reloaded checkpoint did not reproduce the selected score")
    report = dict(snapshot=plan["data"]["snapshot"], initial=initial, best=final, best_epoch=best_epoch,
                  epochs=args.epochs, val_draws=args.val_draws, elapsed_seconds=time.monotonic()-start)
    write_json(out / "validation.json", details)
    write_json(out / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="release directory or portable ZIP")
    parser.add_argument("--index", choices=INDICES, default="pairs")
    parser.add_argument("--tace", type=Path, default=Path("models/TACE-OAM-L.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-draws", type=int, default=8)
    parser.add_argument("--relative", action="store_true",
                        help="Scale the training loss by the target displacement with a 0.1 Å floor")
    parser.add_argument("--species-control", action="store_true",
                        help="Retrain the original Pusher architecture on the identical TACE snapshot")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.val_draws, args.threads) < 1 or args.seed < 0 or not 0 < args.lr < math.inf:
        parser.error("Use a nonnegative seed, positive counts and a finite positive learning rate")
    with flow_numerics(torch.device(args.device)):
        run(args)


if __name__ == "__main__":
    main()
