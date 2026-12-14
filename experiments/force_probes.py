"""Compare two force-conditioning settings on a formula holdout within train."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from .train_soft_modes import examples, train
from train_tace import write_json
from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.inference import flow_numerics
from pusher_model.probe_data import initial_branch, training_probes
from pusher_model.soft_mode_flow import RadialVelocity
from pusher_model.training_data import open_snapshot


def partition(args, state):
    with open_snapshot(args.snapshot) as snapshot:
        rows, digest = training_probes(snapshot, args.snapshot)
        pairs = snapshot.splits["train"]
    if (snapshot.identity != state["data"] or digest != state["probes"]["index_sha256"]
            or len(state["examples"]) != 2 * len(rows)):
        raise ValueError("Training cache and signed probe index disagree")
    held = [int(sha256(r["formula"].encode()).hexdigest(), 16) % 5 == 0 for r in rows]
    parents = {r["parent_id"] for r, keep in zip(rows, held) if keep}
    fit = {r["parent_id"] for r, keep in zip(rows, held) if not keep}
    if not parents or not fit or parents & fit:
        raise ValueError("Require two nonempty, disjoint parent sets")
    # The cache has two consecutive rows per path (-v, +v). Partition before
    # computing normalization, success weights' mean, or any gradient updates.
    mask = torch.tensor(held).repeat_interleave(2)
    records = state["examples"]
    train_pairs = [r for r in pairs if r["parent_id"] in fit]
    accepted = {(r["parent_id"], initial_branch(r["branch"])) for r in train_pairs}
    meta = dict(state["probes"], parents=len(fit), paths=len(rows) - sum(held),
                signed_scans=int((~mask).sum()), accepted_pairs=len(train_pairs),
                accepted_paths=len(accepted), excluded_train_parents=sorted(parents))
    subset = dict(state, examples=records[~mask], probes=meta)
    return subset, records[mask], [r for r, keep in zip(rows, held) if keep]


@torch.no_grad()
def radial_errors(checkpoint, records, rows, device, draws=8):
    """Score the learned scalar flow on the same source radii and times for every run."""
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    setting = state["plan"]["force_probes"]
    net = RadialVelocity(width=state["adapter_config"]["width"], force_probes=setting).to(device)
    net.load_state_dict(state["modules"]["velocity"])
    features = records[:, :-3].to(device)
    modes, target = records[:, -3:-1].to(device).T
    counts = Counter(r["parent_id"] for r in rows)
    weights = torch.tensor([1 / counts[r["parent_id"]] for r in rows], device=device).repeat_interleave(2)
    weights /= weights.sum()
    generator = torch.Generator(device=device).manual_seed(2026)
    axes = torch.arange(int(modes.max()), device=device)
    errors = []
    steps = FLOW_SETTINGS["steps"]
    for i in range(draws):
        noise = torch.randn((len(records), len(axes)), generator=generator, device=device)
        source = ((noise.square() * (axes < modes[:, None])).sum(1) / modes).sqrt()
        source *= FLOW_SETTINGS["source_mode_rms_angstrom"]
        t = (i + torch.rand(source.shape, generator=generator, device=device)) / draws
        velocity = net.radial(features, torch.lerp(source, target, t), t)
        radius = source
        for j in range(steps):
            speed = net.radial(features, radius, torch.full_like(t, j / steps))
            radius = radius + (speed / steps).clamp_min(-.95 * radius)
        errors.append(torch.stack((velocity - (target - source), radius - target)))
    rmse = (torch.stack(errors).square().mean(0) @ weights).sqrt().tolist()
    return dict(velocity_rmse=rmse[0], radius_rmse=rmse[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tace", type=Path, default=Path("models/TACE-OAM-L.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 29, 47])
    parser.set_defaults(epochs=80, lr=.001, batch_size=256, depth_fraction=.65, force_probes="measured")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    with flow_numerics(device):
        subset, records, rows = partition(args, examples(args, device))
        report = dict(snapshot=subset["data"]["snapshot"], fit_parents=subset["probes"]["parents"],
                      holdout_parents=len({r["parent_id"] for r in rows}), holdout_scans=len(records),
                      holdout_formulas=len({r["formula"] for r in rows}), runs=[])
        for seed in args.seeds:
            for setting in ("masked", "measured"):
                folder = args.out / f"s{seed}-{setting}"
                run = argparse.Namespace(**dict(vars(args), seed=seed, force_probes=setting, out=folder))
                train(run, device, state=subset)
                scores = radial_errors(folder / "final.pt", records, rows, device)
                report["runs"].append(dict(seed=seed, force_probes=setting, **scores))
                write_json(args.out / "radial.json", report)
                print(json.dumps(report["runs"][-1]), flush=True)


if __name__ == "__main__":
    main()
