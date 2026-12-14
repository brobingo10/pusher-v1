"""Score coefficient ensembles against validation projections, separately from relaxation."""
import argparse
import os
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from pusher_model.flow_matching import FLOW_SETTINGS
from pusher_model.inference import load_snapshot_flow
from pusher_model.joint_data import coefficient_records
from pusher_model.joint_flow import (JointFlow, coordinates, decode_target, encode_target, matvec,
                                     pad_records, source_coefficients, transport)
from pusher_model.mode_schedule import folded_modes, select_modes
from pusher_model.saddle_modes import prepare_mode_cell
from pusher_model.training_data import open_snapshot
from train_tace import write_json


def score(samples, truth):
    """Energy score with the off-diagonal estimate of the ensemble spread."""
    n = len(samples)
    return float((samples - truth).norm(dim=-1).mean() - torch.pdist(samples).sum()/(n*(n-1)))


def shuffle_modes(coeff, groups, generator):
    """Independently permute draws of each whole eigenspace, preserving its empirical marginal."""
    shuffled = torch.zeros_like(coeff)
    for group in groups[groups.sum(1) > 0].bool():
        perm = torch.randperm(len(coeff), generator=generator)
        shuffled[:, group] = coeff[perm][:, group]
    return shuffled


def compare(net, record, count, generator):
    # Expand a single crystal without allocating repeated copies of its graph.
    record["bonds"] = record["bonds"][record["weights"] > 0]
    record["weights"] = record["weights"][record["weights"] > 0]
    batch = {k: value.expand(count, *value.shape) for k, value in record.items()}
    source = source_coefficients(batch, generator)
    z = transport(net, batch, source)
    joint = decode_target(z)
    truth = record["target"]
    groups = record["groups"]
    field = matvec(batch["basis"], source)
    n = record["basis"].square().sum() / groups.sum()
    rms = field.norm(dim=1, keepdim=True) / n.sqrt()
    fixed = source * (.1 / rms.clamp_min(1.e-12))
    # Matched RMS before the deployment caps, so this diagnostic scores the learned law.
    joint_rms = matvec(batch["basis"], joint).norm(dim=1, keepdim=True) / n.sqrt()
    samples = dict(source=source * FLOW_SETTINGS["source_mode_rms_angstrom"], fixed=fixed,
                   matched=fixed * (joint_rms / .1), shuffled=shuffle_modes(joint, groups, generator),
                   joint=joint)

    def amplitudes(c):
        return (c.square() @ groups.T).sqrt()

    def shares(c):
        return amplitudes(c).square() / c.square().sum(-1, keepdim=True).clamp_min(1.e-18)

    target = encode_target(truth)
    metrics = {}
    for name, x in samples.items():
        s = encode_target(x)
        metrics[name] = dict(signed=score(s, target), amplitude=score(amplitudes(s), amplitudes(target)),
                             composition=score(shares(x), shares(truth)),
                             dominant=float(shares(x).amax(-1).mean()))
    return dict(truth_dominant=float(shares(truth).max()), metrics=metrics)


def summarize(rows):
    parents = defaultdict(list)
    for r in rows:
        parents[r["parent"]].append(r)
    rng = np.random.default_rng(911)
    draws = rng.integers(len(parents), size=(20000, len(parents)))
    out = dict(views=len(rows), parents=len(parents), methods={})
    if "truth_dominant" in rows[0]:
        out["truth_dominant"] = np.mean([np.mean([r["truth_dominant"] for r in family])
                                         for family in parents.values()])
    methods = rows[0]["metrics"]
    for name in methods:
        out["methods"][name] = {}
        for key in methods[name]:
            values = np.array([[np.mean([r["metrics"][model][key] for r in family])
                                for family in parents.values()] for model in (name, "joint")])
            diff = values[1] - values[0]
            ci = np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist()
            out["methods"][name][key] = dict(mean=values[0].mean(), joint_minus=diff.mean(), interval=ci)
    return out


def scheduled_records(snapshot, folder, model):
    """Use blind mode choices and project every label, even those with zero overlap."""
    from pusher_model.joint_data import periodic_average
    from pusher_model.training_data import parent_catalogs
    cells = {}
    for pid, parent, cat in parent_catalogs(snapshot, folder):
        ids = select_modes(cat, 48)
        if model.folded:
            ids = folded_modes(cat, ids)
        cell = prepare_mode_cell(parent, cat, mode_indices=ids, max_sites=48)
        descriptors = model.backbone(model.backbone.prepare([cell.conditioning["geometry"]]))
        cells[pid] = cell, coordinates(cell, descriptors)
    records, labels = [], []
    for row, archived, target in snapshot.pairs("validation"):
        pid = row["parent_id"]
        cell, record = cells[pid]
        field = periodic_average(target, archived.selection, cell.selection)
        coeff = record["dual"] @ torch.tensor(field.flatten(), dtype=record["dual"].dtype)
        labels.append(dict(parent=pid, branch=row["branch"], formula=row["formula"],
                           ids=cell.selection["mode_ids"], target_norm=float(coeff.norm())))
        records.append(dict(record, target=coeff))
    return dict(data=snapshot.identity, labels=labels, tensors=pad_records(records))


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Choose a fresh output directory")
    with open_snapshot(args.snapshot) as snapshot:
        first = load_snapshot_flow(args.checkpoints[0], args.tace)
        if not isinstance(first, JointFlow):
            raise ValueError("Expected a joint coefficient checkpoint")
        if args.scheduled:
            state = scheduled_records(snapshot, args.snapshot.resolve(), first)
        else:
            state = coefficient_records(snapshot, first.backbone, "cpu", split="validation", folded=first.folded)
    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        plan = checkpoint["plan"]
        if plan["data"] != state["data"] or plan.get("internal_holdout") is not None:
            raise ValueError("Expected a full training run on the chosen snapshot")
        model = first if path == args.checkpoints[0] else load_snapshot_flow(path, args.tace)
        if not isinstance(model, JointFlow) or model.folded != first.folded:
            raise ValueError("Evaluate joint coefficient checkpoints with the same mode selection together")
        gen = torch.Generator().manual_seed(args.seed)
        rows = []
        for i, label in enumerate(state["labels"]):
            if not args.scheduled and len(label["ids"]) < 2:
                continue
            record = {k: v[i] for k, v in state["tensors"].items()}
            rows.append(dict(**label, **compare(model.velocity, record, args.draws, gen)))
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if args.scheduled:
            # Relative mode power is undefined for a zero projection.
            for row in rows:
                row.pop("truth_dominant")
                for metric in row["metrics"].values():
                    metric.pop("composition")
                    metric.pop("dominant")
        report = dict(checkpoint=digest, data=state["data"], seed=args.seed, draws=args.draws,
                      scheduled=args.scheduled, folded=model.folded,
                      training_seed=plan["seed"], summary=summarize(rows), rows=rows)
        write_json(args.out / f"{digest[:16]}.json", report)
        print(digest, report["summary"]["parents"], "parents", len(rows), "views", flush=True)


def configure(parser):
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", default=[Path(__file__).resolve().parent / "pusher_model/weights/pusher-tace-joint.pt"])
    parser.add_argument("--tace", type=Path, default=Path(os.environ.get("TACE_CHECKPOINT", "models/TACE-OAM-L.pt")))
    parser.add_argument("--seed", type=int, default=177)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--scheduled", action="store_true", help="Project every target into parent-only selections")


def execute(parser, args):
    if args.draws < 2 or args.seed < 0:
        parser.error("Use two or more draws and a nonnegative seed")
    evaluate(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    execute(parser, parser.parse_args())
