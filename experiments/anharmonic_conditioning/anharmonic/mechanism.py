"""Check global radius calibration and within-view assignment of measured invariants."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from evaluate_joint import shuffle_modes
from pusher.artifacts import load, save, sha
from pusher.runtime import JOINT, JOINT_SHA
from pusher_model.joint_flow import decode_target, encode_target, source_coefficients, transport
from train_joint import fold, subset

from .cache import load_cache
from .metrics import energy_score, scores
from .sampling import read_checkpoint
from .score import bounded_rms, condition, load_velocity, single_batch, summary
from .velocity import PESVelocity, probe_batch

GRID = [math.exp(j / 20) for j in range(-14, 15)]
SEEDS = [13, 17, 29]
TRAIN_DRAWS = 64
EVAL_DRAWS = 512
COLUMNS = (
    "signed",
    "amplitude",
    "direction",
    "composition",
    "rms",
    "bounded_rms",
    "bounded_amplitude",
    "both_capped_rms",
    "clipped",
)
TRAIN = Path("results/train.pt")
DEST = Path("reports/coefficients")
CALIBRATION = DEST / "global-scale.json"


def amplitude_curve(samples, target, groups, grid=GRID):
    """Per-view energy score for each global scale of the *decoded* draws."""
    truth = (encode_target(target).square().unsqueeze(1) @ groups.mT).squeeze(1).sqrt()
    return torch.stack(
        [energy_score((encode_target(samples * scale).square() @ groups.mT).sqrt(), truth) for scale in grid],
        dim=1,
    )


def equal_parent_weights(labels):
    counts = Counter(r["parent"] for r in labels)
    return np.array([1 / (len(counts) * counts[r["parent"]]) for r in labels])


@torch.inference_mode()
def fit_scale():
    """Use only predictions made by fits that excluded the target's entire formula."""
    state = load_cache(TRAIN)
    cache_sha = sha(TRAIN)
    data = probe_batch(state["tensors"], "masked")
    labels = state["labels"]
    weights = equal_parent_weights(labels)
    families = np.asarray([fold(r["formula"]) for r in labels])
    curves, digests = [], {}
    for seed in SEEDS:
        curve = np.full((len(labels), len(GRID)), np.nan)
        for k in range(5):
            loc = Path(f"results/training/s{seed}/fold{k}/masked")
            ckpt = read_checkpoint(loc / "final.pt", full=False)
            plan = ckpt["plan"]
            digest = sha(loc / "final.pt")
            indices = torch.as_tensor(np.flatnonzero(families == k))
            if (
                plan["cache_sha256"] != cache_sha
                or plan["seed"] != seed
                or plan["internal_holdout"] != k
                or plan["variant"] != "masked"
                or plan["train_views"] != len(labels) - len(indices)
                or digest != load(loc / "done.json")["sha256"]
            ):
                raise ValueError("Wrong calibration training fold")
            digests[str(loc)] = digest
            net = PESVelocity(variant="masked")
            net.load_state_dict(ckpt["modules"]["velocity"], strict=True)
            net.eval()
            rng = torch.Generator().manual_seed(913)
            batch = subset(data, indices)
            repeated = subset(batch, torch.arange(len(indices)).repeat(4))
            samples = []
            for _ in range(TRAIN_DRAWS // 4):
                source = source_coefficients(repeated, rng)
                outputs = transport(net, repeated, source)
                samples.append(decode_target(outputs).reshape(4, len(indices), -1))
            x = torch.cat(samples).transpose(0, 1)
            curve[indices.numpy()] = amplitude_curve(x, batch["target"], batch["groups"]).numpy()
        if not np.isfinite(curve).all():
            raise ValueError("Incomplete calibration coverage")
        curves.append(weights @ curve)
        print("Train", seed, "optimum", GRID[int(curves[-1].argmin())])
    mean = np.mean(curves, axis=0)
    optimum = GRID[int(mean.argmin())]
    save(
        CALIBRATION,
        dict(
            split="train",
            cache_sha256=cache_sha,
            views=len(labels),
            parents=len(set(r["parent"] for r in labels)),
            seeds=SEEDS,
            folds=5,
            draws=TRAIN_DRAWS,
            training_checkpoints=digests,
            grid=GRID,
            curves=[x.tolist() for x in curves],
            mean=mean.tolist(),
            optimum=optimum,
        ),
    )
    print("Global scale", optimum, "unscaled", mean[GRID.index(1.0)], "scaled", mean.min())


def rotate_features(batch, offset):
    """Move complete invariant rows among active modes, never any vector axes."""
    if torch.count_nonzero(batch["pes_even"]) or torch.count_nonzero(batch["pes_odd"]):
        raise ValueError("Cannot reassign response vectors between modes")
    valid = batch["groups"].sum(-1) > 0
    if not torch.equal(batch["pes_mask"].bool(), valid) or not torch.equal(valid, valid[:1].expand_as(valid)):
        raise ValueError("Expected identical active modes for a repeated view")
    active = valid[0]
    if not 0 < offset < int(active.sum()):
        raise ValueError("Need a nonidentity cyclic shift")
    x = batch["pes_features"].clone()
    x[:, active] = x[:, active].roll(offset, dims=1)
    return dict(batch, pes_features=x)


def diagnostics(batch, coeff):
    base = {k: v[:1] for k, v in batch.items()}
    metrics = {k: v.item() for k, v in scores(coeff[None], base).items() if torch.isfinite(v).all()}
    metrics.update(bounded_rms(batch, coeff))
    return select(metrics)


def select(d):
    return {k: d[k] for k in COLUMNS if k in d}


def check_replay(got, reference):
    if got.keys() != reference.keys() or any(abs(v - reference[k]) > 2e-6 for k, v in got.items()):
        raise ValueError("Changed original coefficient diagnostic")


@torch.inference_mode()
def evaluate(view):
    fit = load(CALIBRATION)
    if (
        fit["split"] != "train"
        or fit["grid"] != GRID
        or fit["cache_sha256"] != sha(TRAIN)
        or fit["optimum"] != GRID[int(np.argmin(fit["mean"]))]
        or len(fit["training_checkpoints"]) != 15
        or any(sha(Path(d) / "final.pt") != h for d, h in fit["training_checkpoints"].items())
    ):
        raise ValueError("Incompatible calibration")
    original = DEST / f"{view}-s13.json"
    ref = load(original)
    path = Path(f"results/val-{view}.pt")
    state = load_cache(path, "validation", view)
    if (
        ref["cache_sha256"] != sha(path)
        or ref["draws"] != EVAL_DRAWS
        or ref["training_seed"] != 13
        or ref["seed"] != 177
        or ref["view"] != view
        or ref["methods"]["masked"] != JOINT_SHA
    ):
        raise ValueError("Unexpected comparison plan")
    variants = {
        "masked": JOINT,
        "scaled": Path("models/joint-pes-scaled.pt"),
        "scaled_vector": Path("models/joint-pes.pt"),
    }
    if any(sha(p) != ref["methods"][m] for m, p in variants.items()):
        raise ValueError("Changed model")
    nets = {m: load_velocity(p, m, 13, state["data"]) for m, p in variants.items()}
    rng = torch.Generator().manual_seed(177)
    calibration_rows, shifts = [], []
    for i, label in enumerate(state["labels"]):
        count = len(label["ids"])
        if view == "archive" and count < 2:
            continue
        old = ref["rows"][len(calibration_rows)]
        if any(old[k] != v for k, v in label.items()):
            raise ValueError("Mismatched validation view")
        identity = {k: v for k, v in old.items() if k != "metrics"}
        batch = single_batch(state, i, EVAL_DRAWS)
        source = source_coefficients(batch, rng)
        shuffle_modes(source, batch["groups"][0], rng)
        raw = decode_target(transport(nets["masked"], condition(batch, "masked"), source))
        measured = {k: select(old["metrics"][k]) for k in ("masked", "scaled_vector")}
        check_replay(diagnostics(batch, raw), measured["masked"])
        measured["rescaled"] = diagnostics(batch, raw * fit["optimum"])
        calibration_rows.append(dict(**identity, metrics=measured))
        if count < 2:
            continue
        results = {}
        for key, model in (("scaled", nets["scaled"]), ("axes_off", nets["scaled_vector"])):
            # With axes disabled, only the six invariant channels can change.
            inputs = condition(batch, "axes_off")
            base = decode_target(transport(model, inputs, source))
            results[key] = diagnostics(batch, base)
            check_replay(results[key], select(old["metrics"][key]))
            alternatives = []
            for offset in range(1, count):
                changed = rotate_features(inputs, offset)
                y = decode_target(transport(model, changed, source))
                alternatives.append(diagnostics(batch, y))
            results[key + "_shifted"] = {
                k: float(np.mean([r[k] for r in alternatives])) for k in results[key]
            }
        shifts.append(dict(**identity, metrics=results))
    if len(calibration_rows) != len(ref["rows"]):
        raise ValueError("Missed targets")
    full = summary(calibration_rows)
    vs_scale = summary(calibration_rows, reference="rescaled")["methods"]["scaled_vector"]
    allocation = {
        key: summary(shifts, reference=key + "_shifted")["methods"][key] for key in ("scaled", "axes_off")
    }
    save(
        DEST / f"mechanism-{view}.json",
        dict(
            split="validation",
            view=view,
            draws=EVAL_DRAWS,
            scale=fit["optimum"],
            fit_sha256=sha(CALIBRATION),
            reference_sha256=sha(original),
            additional_force_calls=0,
            calibration=full,
            conditioned_vs_rescaled=vs_scale,
            scale_rows=calibration_rows,
            reassignment=dict(
                views=len(shifts),
                parents=len(set(r["parent"] for r in shifts)),
                shifts=sum(len(row["ids"]) - 1 for row in shifts),
                aligned_vs_shifted=allocation,
                rows=shifts,
            ),
        ),
    )
    print(view, "rescaled vs v1", full["methods"]["rescaled"]["amplitude"])
    print(view, "conditioned vs rescaled", vs_scale["amplitude"])
    for key, scores_by_key in allocation.items():
        print(view, key, "aligned vs shifted", scores_by_key["amplitude"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "evaluate"])
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.stage == "fit":
        fit_scale()
    else:
        for v in ("scheduled", "archive"):
            evaluate(v)
