"""Build v1 coefficient views plus matched, daughter-independent probe banks."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from pusher.artifacts import save, sha
from pusher.runtime import native_backend
from pusher_model.inference import flow_numerics
from pusher_model.joint_data import coefficient_records, periodic_average
from pusher_model.joint_flow import JOINT_SETTINGS, coordinates, pad_records
from pusher_model.mode_schedule import select_modes
from pusher_model.saddle_modes import prepare_mode_cell, read_mode_catalog
from pusher_model.tace_encoder import TACE_SHA256, TACEEncoder
from pusher_selector.dataset import checked_json
from train_tace import save as save_pt

from .data import TACE, release, snapshot
from .probes import SETTINGS, measure


def archived_cells(r, pairs, labels):
    """Re-lift full IFCs for expanded views that v1 only needed for projection."""
    lookup = {(x["parent_id"], x["branch"]): x for x in pairs}
    last = None
    for label in labels:
        pid = label["parent"]
        row = lookup[pid, label["branch"]]
        key = pid, row["condition_sha256"], row["spectrum_sha256"]
        if key != last:
            parent = checked_json(r.folder(pid) / "parent.json", row["condition_sha256"])
            cat = read_mode_catalog(
                r.folder(pid) / row["spectrum"], parent["geometry"], expected_sha256=row["spectrum_sha256"]
            )
            last = key
        ids = label["ids"]
        cell = prepare_mode_cell(parent, cat, mode_indices=ids, max_sites=48)
        yield (*key, tuple(ids)), cell


@torch.no_grad()
def scheduled(r, snap, encoder, device):
    """v1 scheduled score, with the same parent-only primary-mode selection."""
    cells, coeffs = {}, {}
    grouped = r.grouped("pairs")
    for pid in sorted(grouped):
        parent, cat, _ = r.parent(pid)
        ids = select_modes(cat, 48)
        cell = prepare_mode_cell(parent, cat, mode_indices=ids, max_sites=48)
        descriptors = encoder(encoder.prepare([cell.conditioning["geometry"]]).to(device)).cpu()
        cells[pid] = cell
        coeffs[pid] = coordinates(cell, descriptors)
    labels, tensors = [], []
    for row, archived, target in snap.pairs(r.split):
        pid = row["parent_id"]
        cell = cells[pid]
        field = periodic_average(target, archived.selection, cell.selection)
        record = coeffs[pid]
        coeff = record["dual"] @ torch.tensor(field.flatten(), dtype=record["dual"].dtype)
        labels.append(
            dict(
                parent=pid,
                formula=row["formula"],
                branch=row["branch"],
                ids=cell.selection["mode_ids"],
                target_norm=float(coeff.norm()),
            )
        )
        tensors.append(dict(record, target=coeff, weight=torch.tensor(1.0 / len(grouped[pid]))))
    state = dict(data=r.identity, labels=labels, tensors=pad_records(tensors), split=r.split, folded=False)
    return state, ((label["parent"], cells[label["parent"]]) for label in labels)


def check_base(state, path):
    """Optional unmodified training-cache comparison, never used to generate features."""
    if (
        state["split"] != "train"
        or sha(path) != "afe4a6b982ab20e85de5144287ee52ae8a6208c0e85da7c558fd7da3ba6c8a0a"
    ):
        raise ValueError("Expected the pinned v1 training cache")
    old = torch.load(path, weights_only=True, map_location="cpu")
    if state["labels"] != old["labels"] or old["split"] != "train":
        raise ValueError("V1 training labels differ")
    for key, value in state["tensors"].items():
        torch.testing.assert_close(value, old["tensors"][key], rtol=0.0, atol=0.0)
    print("All unconditioned training tensors match v1.0 bit for bit")


def check_cache(state, split="train", view="archive"):
    r = release(split)
    if (
        state["data"] != r.identity
        or state.get("split") != split
        or state.get("view") != view
        or state["settings"] != JOINT_SETTINGS
        or state.get("folded") is not False
        or state["probes"] != SETTINGS
        or state["tace_sha256"] != TACE_SHA256
    ):
        raise ValueError("PES cache protocol mismatch")
    labels, tensors = state["labels"], state["tensors"]
    if len(labels) != len(tensors["groups"]) or any(
        x["parent"] not in r.ledger or r.ledger[x["parent"]]["formula"] != x["formula"] for x in labels
    ):
        raise ValueError("Cache has unknown parent or formula")
    if not all(torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Nonfinite training tensors")
    if not torch.equal(tensors["pes_mask"].bool(), tensors["groups"].sum(-1) > 0):
        raise ValueError("Missing training probes")
    return state


def load_cache(path, split="train", view="archive"):
    return check_cache(torch.load(path, weights_only=True, map_location="cpu"), split, view)


def build(args, encoder, device):
    r = release(args.split)
    snap = snapshot(r)
    if args.view == "scheduled":
        state, cells = scheduled(r, snap, encoder, device)
    else:
        state = coefficient_records(snap, encoder, device, split=r.split)
        cells = archived_cells(r, snap.splits[r.split], state["labels"])
    if args.check_v1:
        check_base(state, args.check_v1)
    state.update(
        settings=JOINT_SETTINGS,
        probes=SETTINGS,
        encoder_device=str(device),
        tace_sha256=TACE_SHA256,
        view=args.view,
    )
    unique, records, counts = {}, [], Counter()
    t0 = time.monotonic()
    for i, (key, cell) in enumerate(cells):
        if key not in unique:
            record = {k: state["tensors"][k][i] for k in ("basis", "dual", "groups")}
            response, cost = measure(encoder, cell, record)
            n = len(cost["radii_angstrom"])
            counts.update(views=1, rays=n, force_evaluations=2 * n, atoms=cost["force_probe_atoms"])
            if args.mixed:
                if n == 1:
                    mix = response
                else:
                    mix, _ = measure(encoder, cell, record, mixed=True)
                    counts.update(extra_mixed_evaluations=2, extra_mixed_atoms=2 * len(cell.root_masses))
                response = {**response, **{"mix_" + k: v for k, v in mix.items()}}
            unique[key] = response
        records.append(unique[key])
        if (i + 1) % 50 == 0:
            print(f"Probed {i + 1}/{len(state['labels'])} views in {time.monotonic() - t0:.1f}s")
    if len(records) != len(state["labels"]):
        raise ValueError("Missing probe record")
    state["tensors"].update(pad_records(records))
    state["cost"] = dict(counts)
    check_cache(state, r.split, args.view)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save_pt(args.out, state)
    summary = dict(
        data=state["data"],
        settings=state["probes"],
        split=r.split,
        view=args.view,
        rows=len(records),
        cost=state["cost"],
        cache_sha256=sha(args.out),
        probe_seconds=time.monotonic() - t0,
    )
    save(args.out.with_suffix(".json"), summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", choices=["train", "validation"], default="train")
    p.add_argument("--view", choices=["archive", "scheduled"], default="archive")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tace", type=Path, default=TACE)
    p.add_argument("--check-v1", type=Path)
    p.add_argument("--mixed", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    with native_backend(), flow_numerics(device):
        encoder = TACEEncoder(args.tace).to(device).eval()
        encoder.model.reset_target_property(["energy"])
        build(args, encoder, device)
