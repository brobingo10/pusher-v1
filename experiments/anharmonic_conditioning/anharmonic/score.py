"""Matched 512-draw coefficient scores and paired parent-cluster intervals."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from evaluate_joint import shuffle_modes
from pusher.artifacts import load, save, sha
from pusher.runtime import JOINT, JOINT_SHA
from pusher_model.joint_flow import (
    JointVelocity,
    decode_target,
    encode_target,
    limit_coefficients,
    matvec,
    source_coefficients,
    transport,
)

from .cache import load_cache
from .data import V1
from .estimator import Estimator
from .metrics import energy_score, scores
from .sampling import read_checkpoint
from .statistics import paired_means, weights_for_clusters
from .velocity import VARIANTS, PESVelocity, probe_batch

ABLATIONS = ("zeroed", "axes_off")


def load_velocity(path, variant, seed, identity):
    if variant == "masked" and seed == 13:
        if sha(JOINT) != JOINT_SHA:
            raise ValueError("Invalid production model")
        state = torch.load(JOINT, map_location="cpu", weights_only=True)
        net = JointVelocity()
    else:
        state = read_checkpoint(path)
        if state["plan"]["variant"] != variant:
            raise ValueError("Incorrect conditioning")
        net = PESVelocity(variant=variant)
    plan = state["plan"]
    if plan["seed"] != seed or any(plan["data"][k] != v for k, v in identity.items()):
        raise ValueError("Training seed or data mismatch")
    net.load_state_dict(state["modules"]["velocity"], strict=True)
    return net.eval()


def bounded_rms(batch, coeff):
    """Report v1-capped predictions, plus a sensitivity check capping both sides."""
    n = batch["basis"].square().sum((1, 2)) / batch["groups"].sum((1, 2))
    y = batch["target"]
    truth = matvec(batch["basis"], y).norm(dim=1) / n.sqrt()
    x = limit_coefficients(batch, coeff)
    rms = matvec(batch["basis"], x).norm(dim=1) / n.sqrt()
    y_cap = limit_coefficients(batch, y)
    cap_rms = matvec(batch["basis"], y_cap).norm(dim=1) / n.sqrt()
    z = encode_target(torch.cat((y[:1], y_cap[:1], x), dim=0))
    amplitude = (z.square() @ batch["groups"][0].T).sqrt()
    raw = energy_score(amplitude[None, 2:], amplitude[:1])
    # Dispersion is identical for the two targets.
    change = ((amplitude[2:] - amplitude[1]).norm(dim=1) - (amplitude[2:] - amplitude[0]).norm(dim=1)).mean()
    return dict(
        bounded_rms=energy_score(rms[None, :, None], truth[:1, None]).item(),
        bounded_amplitude=raw.item(),
        both_capped_amplitude=(raw + change).item(),
        both_capped_rms=energy_score(rms[None, :, None], cap_rms[:1, None]).item(),
        capped_target_rms=cap_rms[0].item(),
        target_clipped=float(torch.any(y[0] != y_cap[0])),
        bounded_mean=rms.mean().item(),
        clipped=(x != coeff).any(-1).float().mean().item(),
    )


def axis_score(samples, target):
    """Energy score on unoriented unit axes, via rank-one projectors.

    ||uu^T - vv^T||_F / sqrt(2) = sqrt(1-(u^T v)^2) for unit vectors.
    A one-dimensional space has just one such axis.
    """
    c = torch.cat([target[None], samples]).double()
    norm = c.norm(dim=-1, keepdim=True)
    if torch.any(norm < 1.0e-12):
        raise ValueError("Unresolved direction")
    unit = c / norm
    dist = (1 - (unit @ unit.T).square()).clamp_min(0.0).sqrt()
    dist.fill_diagonal_(0.0)
    n = len(samples)
    return (dist[0, 1:].mean() - dist[1:, 1:].sum() / (2 * n * (n - 1))).item()


def condition(batch, variant):
    if variant not in ABLATIONS:
        return probe_batch(batch, variant)
    # Negative controls on the *same fitted weights* as the primary model.
    inputs = probe_batch(batch, "scaled_vector")
    if variant == "zeroed":
        inputs["pes_mask"] = torch.zeros_like(inputs["pes_mask"])
    else:
        inputs["pes_even"] = torch.zeros_like(inputs["pes_even"])
        inputs["pes_odd"] = torch.zeros_like(inputs["pes_odd"])
    return inputs


def single_batch(state, index, count):
    record = {k: v[index] for k, v in state["tensors"].items()}
    valid = record["weights"] > 0
    for k in ("bonds", "weights"):
        record[k] = record[k][valid]
    return {k: v.expand(count, *v.shape) for k, v in record.items()}


@torch.inference_mode()
def score_rows(state, nets, count, seed, estimator=None):
    rng = torch.Generator().manual_seed(seed)
    rows = []
    for i, label in enumerate(state["labels"]):
        if state["view"] == "archive" and len(label["ids"]) < 2:
            continue
        batch = single_batch(state, i, count)
        source = source_coefficients(batch, rng)
        single = {k: v[:1] for k, v in batch.items()}
        # Match evaluate_joint.compare's generator advance after the source draw.
        shuffle_modes(source, batch["groups"][0], rng)
        metrics = {}
        for variant, net in nets.items():
            if variant == "estimated":
                # Exactly the scalar network and the same mode inputs. This
                # path needs neither the measured response nor any force call.
                mask = (batch["groups"].sum(-1) > 0).to(source)
                features = estimator(single["features"]).expand(count, -1, -1)
                inputs = dict(probe_batch(batch, "masked"), pes_features=features, pes_mask=mask)
            else:
                inputs = condition(batch, variant)
            z = transport(net, inputs, source)
            coeff = decode_target(z)
            if not torch.isfinite(coeff).all():
                raise FloatingPointError("Nonfinite ensemble")
            stats = scores(coeff[None], single)
            metrics[variant] = {k: v.item() for k, v in stats.items() if torch.isfinite(v).all()}
            metrics[variant].update(bounded_rms(batch, coeff))
            if single["target"].norm() > 1.0e-6 and single["groups"].sum() > 1:
                metrics[variant]["axis"] = axis_score(coeff, single["target"][0])
                metrics[variant]["direction_rank_gt1"] = metrics[variant]["direction"]
        rows.append(dict(**label, metrics=metrics, target_l2=single["target"].norm().item()))
    return rows


def verify_v1(rows, view):
    ref = load(V1 / f"docs/evidence/{view}-score.json")
    max_diff = defaultdict(float)
    for row, old in zip(rows, ref["rows"], strict=True):
        if any(row[k] != old[k] for k in ("parent", "branch", "ids")):
            raise ValueError("Different view order")
        for key in ("signed", "amplitude"):
            diff = abs(row["metrics"]["masked"][key] - old["metrics"]["joint"][key])
            max_diff[key] = max(max_diff[key], diff)
    if max(max_diff.values()) > 3.0e-6:
        raise ValueError(f"Baseline scores disagree with v1: {max_diff}")
    return dict(max_diff)


def summary(rows, reference="masked"):
    parents = defaultdict(list)
    formulas = {}
    for row in rows:
        parents[row["parent"]].append(row)
        formulas[row["parent"]] = row["formula"]
    keys = sorted({k for r in rows for k in r["metrics"][reference]})
    clusters = list(formulas.values())
    weights = weights_for_clusters(clusters)

    def mean(values):
        return np.mean(values) if values else np.nan

    def means(name, key):
        return [
            mean([r["metrics"][name][key] for r in family if key in r["metrics"][name]])
            for family in parents.values()
        ]

    methods = {}
    for name in rows[0]["metrics"]:
        methods[name] = {
            k: paired_means(means(reference, k), means(name, k), clusters, weights=weights) for k in keys
        }
    return dict(
        views=len(rows),
        parents=len(parents),
        formulas=len(set(clusters)),
        zero_directions=sum(r["target_l2"] <= 1.0e-6 for r in rows),
        methods=methods,
    )


def evaluate(args):
    torch.set_num_threads(2)
    state = load_cache(args.cache, "validation", args.view)
    for seed in args.training_seeds:
        paths = {v: args.training / f"s{seed}" / "full" / v / "final.pt" for v in args.variants}
        nets = {v: load_velocity(path, v, seed, state["data"]) for v, path in paths.items()}
        if "scaled_vector" in nets:
            for key in ABLATIONS:
                nets[key] = nets["scaled_vector"]
                paths[key] = paths["scaled_vector"]
        estimator = None
        if args.estimator and seed == 13:
            ckpt = read_checkpoint(args.estimator)
            meta = ckpt["estimator"]
            if "scalar" not in nets or meta["source_sha256"] != sha(paths["scalar"]):
                raise ValueError("Estimator needs its frozen scalar control")
            if any(
                not torch.equal(v, ckpt["modules"]["velocity"][k])
                for k, v in nets["scalar"].state_dict().items()
            ):
                raise ValueError("Scalar weights changed in estimated arm")
            estimator = Estimator()
            estimator.load_state_dict(meta["state"], strict=True)
            estimator.eval()
            nets["estimated"] = nets["scalar"]
            paths["estimated"] = args.estimator
        rows = score_rows(state, nets, args.draws, args.seed, estimator)
        result = summary(rows)
        matched = {}
        if seed == 13 and args.draws == 512 and args.seed == 177:
            matched = verify_v1(rows, args.view)
        digests = {k: sha(JOINT if seed == 13 and k == "masked" else v) for k, v in paths.items()}
        report = dict(
            view=args.view,
            seed=args.seed,
            training_seed=seed,
            draws=args.draws,
            cache_sha256=sha(args.cache),
            methods=digests,
            v1_max_abs=matched,
            data=state["data"],
            summary=result,
            rows=rows,
        )
        save(args.out / f"{args.view}-s{seed}.json", report)
        print(args.view, seed, "views", len(rows), "v1 replay", matched)
        for v in nets:
            print(
                v,
                " ".join(
                    f"{k}={result['methods'][v][k]['conditioned']:.5f}"
                    for k in ("signed", "amplitude", "direction", "composition", "rms", "bounded_rms")
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--training", type=Path, default=Path("results/training"))
    p.add_argument("--estimator", type=Path, help="Optional seed-13 scan-predicted ablation")
    p.add_argument("--out", type=Path, default=Path("reports/coefficients"))
    p.add_argument("--view", choices=("scheduled", "archive"), required=True)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--seed", type=int, default=177)
    p.add_argument("--draws", type=int, default=512)
    p.add_argument("--training-seeds", type=int, nargs="+", default=[13, 17, 29])
    args = p.parse_args()
    if "masked" not in args.variants or args.draws < 2:
        p.error("Include the masked control and at least two draws")
    evaluate(args)
