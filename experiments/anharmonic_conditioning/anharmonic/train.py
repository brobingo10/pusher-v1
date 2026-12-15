"""Paired v1.0 joint training runs with train-formula cross-validation."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import torch
from pusher.artifacts import bind, load, save, sha
from pusher.runtime import JOINT, JOINT_SHA
from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.inference import flow_numerics
from pusher_model.joint_flow import (
    JOINT_SETTINGS,
    decode_target,
    encode_target,
    source_coefficients,
    transport,
)
from pusher_model.phonon_diffusion import AdapterConfig
from pusher_model.saddle_modes import MODE_FEATURES
from pusher_model.tace_encoder import TACE_SHA256
from train_joint import fold, subset
from train_tace import save as save_pt

from .cache import load_cache
from .metrics import scores
from .probes import SETTINGS
from .velocity import FORMAT, VARIANTS, PESVelocity, probe_batch

EPOCHS = 50
LR = 0.001
BATCH_SIZE = 128
DEV_DRAWS = 64


@torch.no_grad()
def internal_scores(net, batch, indices):
    gen = torch.Generator(device=batch["target"].device).manual_seed(913)
    # Repeat by an identical factor across all variants of this fold.
    ids = torch.arange(len(indices), device=batch["target"].device).repeat(4)
    repeated = subset(batch, ids)
    samples = []
    for _ in range(DEV_DRAWS // 4):
        source = source_coefficients(repeated, gen)
        z = transport(net, repeated, source)
        samples.append(decode_target(z).reshape(4, len(indices), -1))
    stats = scores(torch.cat(samples, 0).transpose(0, 1), batch)
    values = {key: value.cpu().tolist() for key, value in stats.items()}
    return [
        dict(view=int(idx), **{key: v[i] for key, v in values.items() if v[i] == v[i]})
        for i, idx in enumerate(indices)
    ]


def matched_baseline(net):
    if sha(JOINT) != JOINT_SHA:
        raise ValueError("Changed baseline")
    checkpoint = torch.load(JOINT, map_location="cpu", weights_only=True)
    reference = checkpoint["modules"]["velocity"]
    for k, v in reference.items():
        torch.testing.assert_close(net.state_dict()[k].cpu(), v, rtol=0, atol=0)
    return dict(exact=True, tensors=len(reference), baseline_sha256=JOINT_SHA)


def fit(state, cache_hash, device, out, variant, seed, holdout):
    """Mirror v1.0 training, changing only the velocity input and vector basis."""
    labels = state["labels"]
    cfg = AdapterConfig()
    tensors = {k: v.to(device) for k, v in probe_batch(state["tensors"], variant).items()}
    hold = torch.tensor([fold(r["formula"]) == holdout for r in labels], device=device)
    train = subset(tensors, ~hold)
    size = len(train["target"])
    torch.manual_seed(seed)
    net = PESVelocity(width=cfg.width, variant=variant).to(device)
    net.fit_statistics(train)
    plan = dict(
        data=state["data"],
        cache_sha256=cache_hash,
        variant=variant,
        seed=seed,
        epoch_count=EPOCHS,
        epochs=EPOCHS,
        lr=LR,
        batch_size=BATCH_SIZE,
        optimizer="AdamW",
        schedule="cosine",
        weight_decay=0.01,
        device=str(device),
        torch_version=str(torch.__version__),
        train_views=size,
        total_views=len(labels),
        expanded=sum(r["expanded"] for r in labels),
        internal_holdout=holdout,
        dev_draws=DEV_DRAWS if holdout is not None else None,
        trainable_parameters=sum(p.numel() for p in net.parameters()),
    )
    bind(out / "plan.json", plan)
    if (out / "done.json").is_file():
        if sha(out / "final.pt") != load(out / "done.json")["sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        return
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.05 * LR)
    target = encode_target(train["target"])
    weight = train["weight"] / train["weight"].mean()
    history = []
    t0 = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        gen = torch.Generator(device=device).manual_seed(seed + epoch)
        order = torch.randperm(size, generator=gen, device=device)
        source = source_coefficients(train, gen)
        t = torch.rand(size, generator=gen, device=device)
        path = torch.lerp(source, target, t[:, None])
        total = 0.0
        for ids in order.split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            v = net(subset(train, ids), path[ids], t[ids])
            error = (v - (target[ids] - source[ids])).square().sum(-1)
            loss = (weight[ids] * error).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total = total + loss.detach() * len(ids)
        history.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_mse=float(total / size)))
        schedule.step()
    save(out / "history.json", history)
    elapsed = time.monotonic() - t0
    net.eval()
    if holdout is not None:
        dev = internal_scores(net, subset(tensors, hold), torch.where(hold)[0].cpu().tolist())
        save(out / "dev.json", dev)
    audit = {}
    if variant == "masked" and seed == 13 and holdout is None and device.type == "cuda":
        audit = matched_baseline(net)
    checkpoint = dict(
        format=FORMAT,
        tace_sha256=TACE_SHA256,
        adapter_config=asdict(cfg),
        mode_features=list(MODE_FEATURES),
        flow_settings=FLOW_SETTINGS,
        joint_settings=JOINT_SETTINGS,
        probe_settings=SETTINGS,
        plan=plan,
        epoch=EPOCHS,
        modules=dict(adapter={}, velocity=net.state_dict()),
    )
    save_pt(out / "final.pt", checkpoint)
    save(out / "done.json", dict(sha256=sha(out / "final.pt"), seconds=elapsed, baseline_comparison=audit))
    print(f"{out}  MSE={history[-1]['train_mse']:.6f}  {elapsed:.1f}s", audit or "")


def main(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    cache = load_cache(args.cache)
    digest = sha(args.cache)
    folds = ([None] if not args.cv_only else []) + (list(range(5)) if not args.full_only else [])
    with flow_numerics(device):
        for seed in args.seeds:
            for fold_id in folds:
                split = f"fold{fold_id}" if fold_id is not None else "full"
                for variant in args.variants:
                    out = args.out / f"s{seed}" / split / variant
                    fit(cache, digest, device, out, variant, seed, fold_id)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("results/train.pt"))
    p.add_argument("--out", type=Path, default=Path("results/training"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", nargs="+", type=int, default=[13, 17, 29])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    switch = p.add_mutually_exclusive_group()
    switch.add_argument("--full-only", action="store_true")
    switch.add_argument("--cv-only", action="store_true")
    main(p.parse_args())
