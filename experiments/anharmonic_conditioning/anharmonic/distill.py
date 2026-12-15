"""Train a low-cost probe predictor and test transfer to the fixed scalar flow."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pusher.artifacts import save, sha
from train_joint import fold, subset
from train_tace import save as save_pt

from .cache import load_cache
from .data import release
from .estimator import ESTIMATOR_SETTINGS, Estimator
from .sampling import read_checkpoint
from .statistics import paired_means, weights_for_clusters
from .train import internal_scores
from .velocity import PESVelocity, probe_batch

PLAN = dict(seed=13, epochs=50, batch=128, lr=0.001, optimizer="AdamW", weight_decay=0.01)


def fit(data, holdout):
    mask = torch.tensor([fold(r["formula"]) != holdout for r in data["labels"]])
    x, y, w = [data[k][mask] for k in ("features", "targets", "weight")]
    w /= w.mean()
    torch.manual_seed(PLAN["seed"])
    model = Estimator()
    model.mu.copy_(x.mean(0))
    model.sd.copy_(x.std(0, unbiased=False).clamp_min(1.0e-5))
    opt = torch.optim.AdamW(model.parameters(), lr=PLAN["lr"], weight_decay=PLAN["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, PLAN["epochs"], eta_min=0.00005)
    target = torch.asinh(y.sinh() * model.scale)
    for epoch in range(1, PLAN["epochs"] + 1):
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(PLAN["seed"] + epoch))
        for idx in order.split(PLAN["batch"]):
            opt.zero_grad(set_to_none=True)
            err = model.scaled(x[idx]) - target[idx]
            loss = (err.square().sum(-1) * w[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def score_fold(model, data, training, k):
    labels = data["labels"]
    keep = torch.tensor([fold(x["formula"]) == k for x in labels])
    ids = torch.where(keep)[0].tolist()
    group = subset(probe_batch(data["tensors"], "scalar"), keep)
    active = group["pes_mask"].bool()
    response = model(group["features"])
    truth = group["pes_features"][..., :2]
    rows = []
    # CPU repeat of all three methods on a common source and flow checkpoint.
    predictions = {}
    for name in ["masked", "scalar", "estimated"]:
        variant = "scalar" if name == "estimated" else name
        ckpt = read_checkpoint(training / f"fold{k}" / variant / "final.pt", full=False)
        if ckpt["plan"]["internal_holdout"] != k:
            raise ValueError("Wrong internal fold")
        net = PESVelocity(variant=variant)
        net.load_state_dict(ckpt["modules"]["velocity"], strict=True)
        batch = dict(group, pes_features=response) if name == "estimated" else group
        predictions[name] = internal_scores(net.eval(), batch, ids)
    for j, i in enumerate(ids):
        pred, actual = response[j][active[j]], truth[j][active[j]]
        rows.append(
            dict(
                parent=labels[i]["parent"],
                formula=labels[i]["formula"],
                fold=k,
                measured=actual.tolist(),
                estimated=pred.tolist(),
                metrics={name: vals[j] for name, vals in predictions.items()},
            )
        )
    return rows


def summary(rows):
    parents = defaultdict(list)
    for r in rows:
        parents[r["parent"]].append(r)
    clusters = [v[0]["formula"] for v in parents.values()]
    weights = weights_for_clusters(clusters)

    def values(name, key):
        return [np.mean([v["metrics"][name][key] for v in group]) for group in parents.values()]

    scores = {
        name: {
            k: paired_means(values("masked", k), values(name, k), clusters, weights=weights)
            for k in ("signed", "amplitude", "rms", "rms_mae", "direction")
        }
        for name in ("scalar", "estimated")
    }
    x, y = (np.concatenate([row[k] for row in rows]) for k in ("estimated", "measured"))
    return dict(
        parents=len(parents),
        views=len(rows),
        modes=len(x),
        split="train",
        scores=scores,
        correlation=[float(np.corrcoef(a, b)[0, 1]) for a, b in zip(x.T, y.T, strict=True)],
        rmse=np.sqrt(((x - y) ** 2).mean(0)).tolist(),
    )


def train(args):
    torch.set_num_threads(2)
    data = torch.load(args.scans, map_location="cpu", weights_only=True)
    r = release("train")
    info = data["summary"]
    if (
        info["data"] != r.identity
        or info["index_sha256"] != r.hashes["probes.jsonl"]
        or info["split"] != "train"
        or any(r.ledger[x["parent"]]["formula"] != x["formula"] for x in data["labels"])
    ):
        raise ValueError("Incorrect training scan partition")
    base = load_cache(args.cache)
    results = []
    for k in range(5):
        fitted = fit(data, k)
        results.extend(score_fold(fitted, base, args.training, k))
        print(f"Transferred fold {k}")
    cv = summary(results)
    save(args.report, cv)
    save(args.cache.parent / "estimator-cv.json", results)
    print(cv)
    estimator = fit(data, None)
    source = args.training / "full/scalar/final.pt"
    state = read_checkpoint(source)
    state["estimator"] = dict(
        settings=ESTIMATOR_SETTINGS,
        plan=PLAN,
        training=info,
        source_sha256=sha(source),
        scan_cache_sha256=sha(args.scans),
        state=estimator.state_dict(),
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save_pt(args.out, state)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("results/train.pt"))
    p.add_argument("--scans", type=Path, default=Path("results/scan-train.pt"))
    p.add_argument("--training", type=Path, default=Path("results/training/s13"))
    p.add_argument("--out", type=Path, default=Path("models/joint-pes-estimated.pt"))
    p.add_argument("--report", type=Path, default=Path("reports/estimator.json"))
    train(p.parse_args())
