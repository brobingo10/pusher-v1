"""Generate from validation parents alone and compare raw TACE energies before relaxation."""
import argparse
from collections import defaultdict
from itertools import batched
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from pusher_model.mode_schedule import select_modes
from pusher_model.inference import WEIGHTS_SHA256, flow_numerics, load_flow, load_snapshot_flow
from pusher_model.saddle_experiment import _file_hash, _fingerprint
from pusher_model.saddle_modes import prepare_mode_cell, read_mode_catalog
from pusher_model.tace_encoder import TACEEncoder
from pusher_model.training_data import _verified, open_snapshot
from experiments.train_cartesian import prepare, validate
from train_tace import write_json


def validation_parents(directory, plan):
    """Use the primary parent spectrum and the same mode selection as predict.py."""
    with open_snapshot(directory, Path(plan["data"]["index"]).stem) as snapshot:
        if snapshot.identity != plan["data"]:
            raise ValueError("Use the snapshot recorded in the training checkpoint")
        ids = {r["parent_id"] for r in snapshot.splits["validation"]}
        meta = json.loads((directory / "manifest.json").read_bytes())
        ledger = _verified(directory / "ledger.jsonl", meta["hashes"]["ledger.jsonl"])
        for row in map(json.loads, ledger.splitlines()):
            if row["parent_id"] not in ids:
                continue
            ids.remove(row["parent_id"])
            folder = snapshot.root / "data" / row["parent_id"]
            screen = json.loads(_verified(folder / "screen.json", row["screen_sha256"]))
            if row["split"] != "validation" or screen["decision"] != "qualified":
                raise ValueError(f"Unqualified validation parent {folder}")
            raw = json.loads(_verified(folder / "parent.json", screen["condition_sha256"]))
            catalog = read_mode_catalog(folder / "spectrum.npz", raw["geometry"],
                                        expected_sha256=screen["spectrum_sha256"])
            modes = select_modes(catalog, 48)
            cell = prepare_mode_cell(raw, catalog, mode_indices=modes, max_sites=48) if modes else None
            yield row["parent_id"], row["formula"], cell
        if ids:
            raise ValueError(f"Validation parents missing from ledger: {sorted(ids)}")


@torch.inference_mode()
def draw(model, energy_model, cell, device, seed, count):
    """Use identical initial displacements for the baseline and the trained flow."""
    cells = [cell]
    context = model.encode(model.prepare_batch(cells).to(device), cells)
    parent = cell.conditioning["geometry"]
    geometries = [parent]
    generator = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    for _ in range(count):
        source, _ = model.sample_source(context, cells, generator, rng)
        for field in (source, model.integrate(context, source)):
            frac = model.fractional(context, field)
            geometries.append(dict(parent, fractional_coordinates=frac.tolist()))

    # No energy feedback enters the ODE. Evaluate the parent in the same generation cell.
    energies = []
    for chunk in batched(geometries, 4):
        data = energy_model.prepare(chunk).to(device)
        energies.extend(energy_model.model(data)["energy"].reshape(-1).tolist())
    if not np.isfinite(energies).all():
        raise FloatingPointError("Invalid energy in raw generation")
    deltas = (np.array(energies[1:]) - energies[0]) * 1000 / len(parent["species"])
    return geometries, deltas.reshape(count, 2)


def evaluate(args):
    device = torch.device(args.device)
    digest = _file_hash(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    if digest == WEIGHTS_SHA256:
        # Compare the released flow on the same TACE parents, phonons, seeds and
        # potential as the new flow. Only the generator weights and encoder change.
        protocol = _file_hash(Path(__file__).resolve().parents[1] / "pusher_model/settings.json")
        model = load_flow(args.checkpoint, protocol, device)
        energy_model = TACEEncoder(args.tace).to(device).eval()
        with open_snapshot(args.snapshot) as snapshot:
            plan = dict(data=snapshot.identity)
            examples = prepare(model, snapshot, "validation", device)
        epoch = None
        scores, pairs = validate(model, examples, args, device, endpoints=True)
        write_json(args.out / "validation.json", pairs)
        write_json(args.out / "summary.json", dict(data=plan["data"], metrics=scores,
                   seed=args.seed, batch_size=args.batch_size, val_draws=args.val_draws))
        print("Released checkpoint on archived validation pairs", scores, flush=True)
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        plan, epoch = checkpoint["plan"], checkpoint["epoch"]
        model = load_snapshot_flow(args.checkpoint, args.tace, device)
        energy_model = (model.backbone if isinstance(model.backbone, TACEEncoder)
                        else TACEEncoder(args.tace).to(device).eval())
    energy_model.model.reset_target_property(["energy"])
    results, skipped = [], []
    scores = defaultdict(list)
    for pid, formula, cell in validation_parents(args.snapshot.resolve(), plan):
        if cell is None:
            skipped.append(pid)
            continue
        seed = int(_fingerprint([args.seed, pid, "validation-generation"])[:15], 16)
        geometries, deltas = draw(model, energy_model, cell, device, seed, args.draws)
        result = dict(parent_id=pid, formula=formula, seed=seed, selection=cell.selection,
                      parent=geometries[0], draws=[])
        for i, (prior, final) in enumerate(deltas):
            result["draws"].append(dict(source=geometries[2*i+1], generated=geometries[2*i+2],
                                        source_delta_mev_atom=prior, generated_delta_mev_atom=final))
        results.append(result)
        for k, values in zip(("source", "generated"), deltas.T, strict=True):
            scores[k].append(values)
    summary = dict(checkpoint_sha256=digest, snapshot=plan["data"]["snapshot"],
                   epoch=epoch, parents=len(results), skipped=skipped, seed=args.seed,
                   draws_per_parent=args.draws, draws=len(results)*args.draws)
    for name, values in scores.items():
        a = np.stack(values)
        summary[name] = dict(median_delta_mev_atom=float(np.median(a)),
                             lower_than_parent=int((a < 0).sum()),
                             parents_with_lower_draw=int((a.min(1) < 0).sum()))
    with (args.out / "draws.jsonl").open("w") as stream:
        for row in results:
            print(json.dumps(row, allow_nan=False), file=stream)
    report = json.dumps(summary, allow_nan=False, indent=2)
    (args.out / "energy.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="local release directory")
    parser.add_argument("--checkpoint", required=True, type=Path, help="trained flow or released pusher_model/weights/flow.pt")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tace", type=Path, default=Path("models/TACE-OAM-L.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32, help="released flow validation batch size")
    parser.add_argument("--val-draws", type=int, default=8, help="released flow draws per validation pair")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if min(args.draws, args.batch_size, args.val_draws) < 1 or args.seed < 0:
        parser.error("Provide a nonnegative seed and positive batch size and draw counts")
    torch.set_num_threads(2)
    with flow_numerics(torch.device(args.device)):
        evaluate(args)
