"""Train a joint flow over signed projected soft-mode coefficients."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.inference import flow_numerics
from pusher_model.joint_data import coefficient_records
from pusher_model.joint_flow import (JOINT_FORMAT, JOINT_SETTINGS, JointVelocity,
                                     encode_target, source_coefficients, transport)
from pusher_model.phonon_diffusion import AdapterConfig
from pusher_model.saddle_modes import MODE_FEATURES
from pusher_model.tace_encoder import TACE_SHA256, TACEEncoder
from pusher_model.training_data import open_snapshot
from train_tace import save, write_json


def examples(args, device):
    with open_snapshot(args.snapshot) as snapshot:
        if args.cache and args.cache.exists():
            state = torch.load(args.cache, map_location="cpu", weights_only=True)
            if (state["data"] != snapshot.identity or state.get("settings") != JOINT_SETTINGS
                    or state.get("split") != "train" or state.get("folded") != args.folded
                    or torch.device(state["encoder_device"]).type != torch.device(device).type):
                raise ValueError("Training cache and snapshot or settings disagree")
        else:
            encoder = TACEEncoder(args.tace).to(device).eval()
            state = coefficient_records(snapshot, encoder, device, split="train", folded=args.folded)
            state["settings"] = JOINT_SETTINGS
            state["encoder_device"] = str(device)
            if args.cache:
                args.cache.parent.mkdir(parents=True, exist_ok=True)
                save(args.cache, state)
    return state


def fold(formula):
    return int(sha256(formula.encode()).hexdigest(), 16) % 5


def subset(data, ids):
    return {k: v[ids] for k, v in data.items()}


@torch.no_grad()
def diagnostic(velocity, batch, draws=16):
    """Proper energy score in transformed coefficient space on unseen training formulas."""
    generator = torch.Generator(device=batch["target"].device).manual_seed(913)
    y = encode_target(batch["target"])
    samples = torch.stack([transport(velocity, batch, source_coefficients(batch, generator))
                           for _ in range(draws)], 1)
    def score(x, target):
        dist = (x - target[:, None]).norm(dim=-1).mean(1)
        within = torch.cdist(x, x)
        return dist - .5 * within.sum((1, 2)) / (draws * (draws-1))
    weight = batch["weight"] / batch["weight"].sum()
    def power(x):
        return (x.square() @ batch["groups"].mT).sqrt()
    amp = score(power(samples), power(y[:, None]).squeeze(1))
    return dict(signed_score=float(weight @ score(samples, y)), amplitude_score=float(weight @ amp),
                mean_norm=float(weight @ samples.norm(dim=-1).mean(1)), target_norm=float(weight @ y.norm(dim=-1)))


def train(args, device):
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Choose a fresh output directory")
    encoder_device = torch.device(args.encoder_device or device)
    # CPU reductions in the archived TACE descriptors depend on the thread count.
    previous = torch.get_num_threads()
    try:
        if encoder_device.type == "cpu":
            torch.set_num_threads(4)
        state = examples(args, encoder_device)
    finally:
        torch.set_num_threads(previous)
    torch.manual_seed(args.seed)
    labels = state["labels"]
    tensors = {k: v.to(device) for k, v in state["tensors"].items()}
    hold = torch.tensor([fold(r["formula"]) == args.holdout for r in labels], device=device)
    train_set = subset(tensors, ~hold)
    dev = subset(tensors, hold) if args.holdout is not None else None
    config = AdapterConfig()
    velocity = JointVelocity(width=config.width, folded=args.folded).to(device)
    velocity.fit_statistics(train_set)
    opt = torch.optim.AdamW(velocity.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.05*args.lr)
    size = len(train_set["target"])
    plan = dict(data=state["data"], settings=JOINT_SETTINGS, seed=args.seed, epochs=args.epochs,
                lr=args.lr, batch_size=args.batch_size, optimizer="AdamW", weight_decay=.01,
                schedule="cosine", device=str(device), torch_version=str(torch.__version__),
                train_views=size, total_views=len(labels), expanded=sum(r["expanded"] for r in labels),
                internal_holdout=args.holdout, trainable_parameters=sum(p.numel() for p in velocity.parameters()))
    if args.folded:
        plan.update(folded=True, encoder_device=state["encoder_device"])
    write_json(args.out / "plan.json", plan)
    write_json(args.out / "views.json", labels)
    target = encode_target(train_set["target"])
    weight = train_set["weight"] / train_set["weight"].mean()
    history = []
    for epoch in range(1, args.epochs + 1):
        gen = torch.Generator(device=device).manual_seed(args.seed + epoch)
        order = torch.randperm(size, generator=gen, device=device)
        source = source_coefficients(train_set, gen)
        t = torch.rand(size, generator=gen, device=device)
        path = torch.lerp(source, target, t[:, None])
        total = 0.
        for ids in order.split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            velocity_hat = velocity(subset(train_set, ids), path[ids], t[ids])
            error = (velocity_hat - (target[ids] - source[ids])).square().sum(-1)
            loss = (weight[ids] * error).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(velocity.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total = total + loss.detach() * len(ids)
        history.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_mse=float(total / size)))
        schedule.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            if dev is not None:
                history[-1].update(diagnostic(velocity, dev))
            print(history[-1], flush=True)
            write_json(args.out / "history.json", history)
    save(args.out / "final.pt", dict(format=JOINT_FORMAT, tace_sha256=TACE_SHA256,
         adapter_config=asdict(config), mode_features=list(MODE_FEATURES), flow_settings=FLOW_SETTINGS,
         joint_settings=JOINT_SETTINGS, plan=plan, epoch=args.epochs,
         modules=dict(adapter={}, velocity=velocity.state_dict())))


def configure(parser):
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--folded", action="store_true", help="Train on every compatible unstable eigenspace")
    parser.add_argument("--tace", type=Path, default=Path(os.environ.get("TACE_CHECKPOINT", "models/TACE-OAM-L.pt")))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--holdout", type=int, choices=range(5), help="Reserve this internal training formula fold")
    parser.add_argument("--encoder-device", help="Override the device used to prepare a fresh training cache")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def execute(parser, args):
    if min(args.batch_size, args.epochs) <= 0 or args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected positive training settings and a nonnegative seed")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    with flow_numerics(device):
        train(args, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    execute(parser, parser.parse_args())
