"""Fit a conditional soft-mode flow to the training partition of the signed probe archive."""

import argparse
from dataclasses import asdict
import json
from math import isfinite
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from pusher_model.anharmonic import PROBE_FLOW_FORMAT, PROBE_SETTINGS
from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.inference import flow_numerics
from pusher_model.phonon_diffusion import AdapterConfig
from pusher_model.probe_data import prepare_probes, training_probes
from pusher_model.saddle_modes import MODE_FEATURES
from pusher_model.soft_mode_flow import MODE_FLOW_FORMAT, MODE_FLOW_SETTINGS, RadialVelocity
from pusher_model.tace_encoder import TACE_SHA256, TACEEncoder
from pusher_model.training_data import open_snapshot
from train_tace import save, write_json


def examples(args, device):
    with_forces = args.force_probes is not None
    with open_snapshot(args.snapshot) as snapshot:
        if args.cache and args.cache.exists():
            state = torch.load(args.cache, map_location="cpu", weights_only=True)
            _, digest = training_probes(snapshot, args.snapshot)
            if (state["data"] != snapshot.identity or state["probes"]["index_sha256"] != digest
                    or state["probes"].get("force_response") != (PROBE_SETTINGS if with_forces else None)
                    or state["probes"]["target_depth_fraction"] != args.depth_fraction):
                raise ValueError("Probe cache does not match this snapshot, conditioning or target fraction")
        else:
            encoder = TACEEncoder(args.tace).eval().to(device)
            values, meta = prepare_probes(encoder, snapshot, args.snapshot, device, args.depth_fraction,
                                          with_forces=with_forces)
            state = dict(data=snapshot.identity, probes=meta, examples=values)
            if args.cache:
                args.cache.parent.mkdir(parents=True, exist_ok=True)
                save(args.cache, state)
    return state


def train(args, device, *, state=None):
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Choose a fresh run directory")
    if state is None:
        state = examples(args, device)
    # Reset after TACE initialization so caching has no effect on the new layers.
    torch.manual_seed(args.seed)
    records = state["examples"].to(device)
    features = records[:, :-3]
    modes, target, weight = records[:, -3:].T
    weight = weight / weight.mean()
    max_modes = int(modes.max().item())
    config = AdapterConfig()
    velocity = RadialVelocity(width=config.width, force_probes=args.force_probes).to(device)
    velocity.fit_statistics(features)
    opt = torch.optim.AdamW(velocity.parameters(), lr=args.lr, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.05*args.lr)
    plan = dict(data=state["data"], probes=state["probes"], epochs=args.epochs, seed=args.seed,
                batch_size=args.batch_size, lr=args.lr, trainable_parameters=sum(p.numel() for p in velocity.parameters()),
                optimizer="AdamW", weight_decay=1.e-4, schedule="cosine", selection="fixed_final_epoch",
                device=str(device), torch_version=str(torch.__version__), success_weight=3)
    if args.force_probes:
        plan["force_probes"] = args.force_probes
    write_json(args.out / "plan.json", plan)
    print(json.dumps(plan["probes"]), flush=True)
    history = []
    # Within the sampled direction, the RMS radius of independent Gaussian mode
    # amplitudes is chi distributed for orthogonal unit-RMS standing waves.
    axes = torch.arange(max_modes, device=device)
    scale = MODE_FLOW_SETTINGS["radius_scale_angstrom"]
    for epoch in range(1, args.epochs+1):
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        order = torch.randperm(len(records), generator=generator, device=device)
        gaussian = torch.randn((len(records), max_modes), device=device, generator=generator)
        source = (gaussian.square() * (axes < modes[:, None])).sum(1).div(modes).sqrt()
        source = source * FLOW_SETTINGS["source_mode_rms_angstrom"]
        times = torch.rand(len(records), device=device, generator=generator)
        path = torch.lerp(source, target, times)
        total = torch.zeros((), device=device)
        for ids in order.split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            speed = velocity.radial(features[ids], path[ids], times[ids])
            error = (speed - (target[ids] - source[ids])).square()
            loss = (error * weight[ids]).mean() / scale**2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(velocity.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += (error.detach() * weight[ids]).sum()
        score = (total / len(records)).sqrt().item()
        history.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_radial_rmse=score))
        schedule.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch}   training radial velocity RMSE {score:.6f}", flush=True)
            write_json(args.out / "history.json", history)
    checkpoint_format = PROBE_FLOW_FORMAT if args.force_probes else MODE_FLOW_FORMAT
    save(args.out / "final.pt", dict(format=checkpoint_format, tace_sha256=TACE_SHA256,
         adapter_config=asdict(config), mode_features=list(MODE_FEATURES), flow_settings=FLOW_SETTINGS,
         mode_flow_settings=MODE_FLOW_SETTINGS, plan=plan, epoch=args.epochs,
         modules=dict(adapter={}, velocity=velocity.state_dict())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tace", type=Path, default=Path("models/TACE-OAM-L.pt"))
    parser.add_argument("--cache", type=Path, help="Optional training-only tensor cache")
    parser.add_argument("--force-probes", choices=("measured", "masked"),
                        help="Use signed force residuals or a matched zero-input control")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--depth-fraction", type=float, default=.65)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (args.seed < 0 or min(args.epochs, args.batch_size) < 1 or not 0 < args.depth_fraction <= 1
            or not isfinite(args.lr) or args.lr <= 0):
        parser.error("Require positive training settings, a nonnegative seed, and 0 < depth fraction ≤ 1")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    with flow_numerics(device):
        train(args, device)


if __name__ == "__main__":
    main()
