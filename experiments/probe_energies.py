"""Pair fresh draws on the train-only holdout created by experiments.force_probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate_tace import draw
from train_tace import write_json
from pusher_model.inference import flow_numerics, load_snapshot_flow
from pusher_model.mode_schedule import select_modes
from pusher_model.probe_data import training_probes
from pusher_model.saddle_experiment import _fingerprint
from pusher_model.saddle_modes import prepare_mode_cell, read_mode_catalog
from pusher_model.training_data import _verified, open_snapshot


def summary(values):
    return dict(median_delta_mev_atom=float(np.median(values)), lower_than_parent=int((values < 0).sum()),
                below_minus_one_mev_atom=int((values < -1).sum()),
                parents_with_lower_draw=int((values.min(axis=1) < 0).sum()))


def paired_summary(results):
    """Keep the four paired draws from each parent together when resampling."""
    values = {key: np.array([row[key] for row in results.values()])
              for key in ("source", "masked", "measured")}
    a, b = values["masked"], values["measured"]
    difference = (b < 0).mean(1) - (a < 0).mean(1)
    resamples = np.random.default_rng(13).choice(difference, size=(20000, len(difference)))
    interval = np.quantile(resamples.mean(1), [.025, .975])
    paired = dict(lower_fraction_gain=float(difference.mean()), parent_bootstrap_ci95=interval.tolist(),
                  measured_below_masked=int((b < a).sum()), tied=int((a == b).sum()))
    return dict(paired=paired, **{k: summary(v) for k, v in values.items()})


@torch.inference_mode()
def compare(args, snapshot, device):
    rows, digest = training_probes(snapshot, args.snapshot)
    parents = {r["parent_id"]: r for r in rows}
    nets = {}
    excluded = None
    for setting in ("masked", "measured"):
        checkpoint = args.run / f"s{args.seed}-{setting}" / "final.pt"
        plan = torch.load(checkpoint, weights_only=True, map_location="cpu")["plan"]
        ids = plan["probes"].get("excluded_train_parents")
        if (plan["data"] != snapshot.identity or plan["probes"]["index_sha256"] != digest
                or plan["seed"] != args.seed or plan["force_probes"] != setting or not ids
                or not set(ids) <= parents.keys() or (excluded is not None and ids != excluded)):
            raise ValueError("Expected matched development checkpoints on the train-only holdout")
        excluded = ids
        nets[setting] = load_snapshot_flow(checkpoint, args.tace, device)
    scorer = nets["measured"].backbone
    results, skipped = {}, []
    for pid in excluded:
        row = parents[pid]
        folder = snapshot.root / row["parent_dir"]
        parent = json.loads(_verified(folder / "parent.json", row["condition_sha256"]))
        screen = json.loads((folder / "screen.json").read_bytes())
        catalog = read_mode_catalog(folder / "spectrum.npz", parent["geometry"],
                                    expected_sha256=screen["spectrum_sha256"])
        modes = select_modes(catalog, 48)
        if not modes:
            skipped.append(pid)
            continue
        cell = prepare_mode_cell(parent, catalog, mode_indices=modes, max_sites=48)
        seed = int(_fingerprint([2026, pid, "training-probe-draws"])[:15], 16)
        baseline, a = draw(nets["masked"], scorer, cell, device, seed, 4)
        conditioned, b = draw(nets["measured"], scorer, cell, device, seed, 4)
        if baseline[1::2] != conditioned[1::2]:
            raise ValueError(f"Unpaired starting displacements for {pid}")
        results[pid] = dict(source=a[:, 0].tolist(), masked=a[:, 1].tolist(), measured=b[:, 1].tolist())
        if len(results) % 25 == 0:
            print(f"Scored {len(results)} parents", flush=True)
    report = dict(snapshot=snapshot.identity["snapshot"], seed=args.seed, parents=len(results),
                  draws=4 * len(results), skipped=skipped, **paired_summary(results))
    write_json(args.run / f"energy-s{args.seed}.json", dict(report, deltas_mev_atom=results))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13, help="Training seed of the paired checkpoints")
    parser.add_argument("--tace", type=Path, default=Path("models/TACE-OAM-L.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    with flow_numerics(device), open_snapshot(args.snapshot) as snapshot:
        compare(args, snapshot, device)
