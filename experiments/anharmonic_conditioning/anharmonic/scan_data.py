"""Training-only per-eigenspace response labels, including failed paths."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
from pusher.artifacts import save, sha
from pusher.runtime import native_backend
from pusher_model.anharmonic import force_response
from pusher_model.inference import flow_numerics
from pusher_model.joint_flow import coordinates
from pusher_model.saddle_modes import prepare_mode_cell, read_mode_catalog
from pusher_model.tace_encoder import TACEEncoder
from pusher_selector.dataset import checked_json
from train_tace import save as save_pt

from .data import TACE, release
from .scans import check_scan


def descriptors(r, rows, device):
    parents = {x["parent_id"]: x["condition_sha256"] for x in rows}
    encoder = TACEEncoder(TACE).to(device).eval()
    cache = {}
    with torch.no_grad():
        for batch in batched(parents.items(), 8):
            geoms = [checked_json(r.folder(pid) / "parent.json", digest)["geometry"] for pid, digest in batch]
            features = encoder(encoder.prepare(geoms).to(device)).cpu()
            chunks = features.split([len(g["species"]) for g in geoms])
            for (pid, _), chunk in zip(batch, chunks, strict=True):
                cache[pid] = chunk
            if len(cache) % 200 == 0:
                print(f"Encoded {len(cache)}/{len(parents)} parents")
    return cache


def build(device, out):
    r = release("train")
    rows = [row for row in r.rows("probes") if len(row["mode_ids"]) == 1]
    desc = descriptors(r, rows, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    latest = None
    features, metadata, observations = [], [], []
    counts = Counter(x["parent_id"] for x in rows)
    for i, row in enumerate(rows):
        pid = row["parent_id"]
        if row["formula"] != r.ledger[pid]["formula"] or not re.fullmatch(
            "data/" + re.escape(pid) + r"/path-\d+", row["path"]
        ):
            raise ValueError("Invalid scan identity")
        key = pid, row["condition_sha256"], row["spectrum_sha256"]
        folder = r.folder(pid)
        if key != latest:
            parent = checked_json(folder / "parent.json", row["condition_sha256"])
            cat = read_mode_catalog(
                folder / row["spectrum"], parent["geometry"], expected_sha256=row["spectrum_sha256"]
            )
            latest = key
        cell = prepare_mode_cell(
            dict(parent, ifc_graph=None), cat, mode_indices=row["mode_ids"], max_sites=48
        )
        d = folder / Path(row["path"]).name
        info = checked_json(d / "direction.json", row["direction_sha256"])
        samples = checked_json(d / "probes.json", row["probes_sha256"])["samples"]
        if info["selection"] != cell.selection or info["generation_parent"] != cell.conditioning["geometry"]:
            raise ValueError("Inconsistent single-mode cell")
        # No amplitude or energy outside the inner pair enters either input or label.
        obs, _, _, _ = check_scan(info, samples)
        site = desc[pid][cell.selection["source_site"]]
        features.append(coordinates(cell, site)["features"][0])
        observations.append(obs)
        metadata.append(dict(parent=pid, formula=row["formula"], path=row["path"]))
        if (i + 1) % 500 == 0:
            print(f"Checked {i + 1}/{len(rows)} scans")
    target = force_response(*torch.tensor(observations, dtype=torch.float64).T).float()
    # Antipodal rays are equivalent. The signed scalar even response becomes
    # its modulus, as in the production scalar branch.
    target[:, 0].abs_()
    summary = dict(
        data=r.identity,
        split="train",
        index_sha256=r.hashes["probes.jsonl"],
        paths=len(rows),
        parents=len(desc),
        formulas=len({e["formula"] for e in rows}),
        encoder_device=str(device),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    save_pt(
        out,
        dict(
            summary=summary,
            labels=metadata,
            features=torch.stack(features),
            targets=target,
            weight=torch.tensor([1 / counts[x["parent_id"]] for x in rows]),
        ),
    )
    save(out.with_suffix(".json"), dict(summary, cache_sha256=sha(out)))
    print(summary["paths"], "training paths from", summary["parents"], "parents")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/scan-train.pt"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    with native_backend(), flow_numerics(device):
        build(device, args.out)
