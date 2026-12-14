"""Training views of the verified daughters in commensurate soft-mode cells."""
from collections import Counter
from io import BytesIO
from itertools import batched
import json

import numpy as np
import torch

from .joint_flow import coordinates, pad_records
from .mode_schedule import folded_modes, select_modes
from .saddle_modes import catalog_from_arrays, generation_matrix, prepare_mode_cell
from .training_data import _verified


def lift_target(field, old, new):
    """Repeat the mapped displacement exactly, using image cosets of the old cell."""
    matrix = np.asarray(old["generation_matrix"])
    change = np.linalg.solve(matrix, new["generation_matrix"])
    if not np.allclose(change, np.rint(change), atol=1.e-8, rtol=0):
        raise ValueError("Daughter is not periodic in the new mode cell")
    det = round(np.linalg.det(matrix))
    adj = np.rint(det * np.linalg.inv(matrix)).astype(int)

    def labels(selection):
        images = np.array(selection["source_image"]) @ adj.T % det
        return [(s, *r) for s, r in zip(selection["source_site"], images, strict=True)]

    lookup = dict(zip(labels(old), field, strict=True))
    if len(lookup) != len(field):
        raise ValueError("Repeated source image")
    return np.stack([lookup[key] for key in labels(new)])


def extended_modes(catalog, original):
    """Include competing modes that fit alongside the original selection."""
    ids = list(original)
    for i in range(len(catalog.modes)):
        if len(ids) >= 3:
            break
        if i in ids:
            continue
        try:
            generation_matrix(catalog, ids + [i], max_sites=48)
        except ValueError as exc:
            if "site budget" not in str(exc).lower():
                raise
        else:
            ids.append(i)
    return sorted(ids)


def views_for_pair(parent, catalog, cell, target, folded):
    ids = cell.selection["mode_ids"]
    if folded:
        # Include the original cell and as much of the default joint selection
        # as can be hosted alongside it. Keep every label exactly periodic.
        expanded = list(ids)
        for i in select_modes(catalog, 48):
            if i in expanded:
                continue
            try:
                generation_matrix(catalog, expanded + [i], max_sites=48)
            except ValueError as exc:
                if "site budget" not in str(exc).lower():
                    raise
            else:
                expanded.append(i)
        choices = [folded_modes(catalog, ids), folded_modes(catalog, expanded)]
    else:
        extra = extended_modes(catalog, ids)
        choices = [ids, extra] if len(extra) > len(ids) else [ids]
    for chosen in dict.fromkeys(map(tuple, choices)):
        if chosen == tuple(ids):
            yield cell, target
        else:
            # Lifting the IFC graph is unnecessary for projection and the mode features.
            enlarged = prepare_mode_cell(dict(parent, ifc_graph=None), catalog,
                                         mode_indices=chosen, max_sites=48)
            yield enlarged, lift_target(target, cell.selection, enlarged.selection)


@torch.no_grad()
def coefficient_records(snapshot, encoder, device, *, split, folded=False):
    if split not in ("train", "validation"):
        raise ValueError("Use the training or validation partition")
    pairs = snapshot.splits[split]
    parents = {row["parent_id"]: row for row in pairs}
    cache = {}
    for batch in batched(parents.values(), 8):
        geometries = [json.loads(_verified(snapshot.root / r["parent_dir"] / "parent.json",
                                           r["condition_sha256"]))["geometry"] for r in batch]
        desc = encoder(encoder.prepare(geometries).to(device)).cpu()
        for r, values in zip(batch, desc.split([len(g["species"]) for g in geometries]), strict=True):
            cache[r["parent_id"]] = values
    counts = Counter(r["parent_id"] for r in pairs)
    records, labels = [], []
    previous = None
    for i, (row, cell, target) in enumerate(snapshot.pairs(split)):
        pid = row["parent_id"]
        key = (pid, row["condition_sha256"], row["spectrum_sha256"])
        if key != previous:
            folder = snapshot.root / row["parent_dir"]
            parent = json.loads(_verified(folder / "parent.json", row["condition_sha256"]))
            with np.load(BytesIO(_verified(folder / row["spectrum"], row["spectrum_sha256"]))) as arrays:
                catalog = catalog_from_arrays(parent["geometry"], arrays)
            previous = key
        views = list(views_for_pair(parent, catalog, cell, target, folded))
        for view, field in views:
            site = cache[pid][view.selection["source_site"]]
            record = coordinates(view, site)
            record["target"] = record["dual"] @ torch.tensor(field.flatten(), dtype=site.dtype)
            record["weight"] = torch.tensor(1./(counts[pid]*len(views)))
            records.append(record)
            labels.append(dict(parent=pid, formula=row["formula"], branch=row["branch"],
                               expanded=view is not cell, ids=view.selection["mode_ids"]))
        if (i+1) % 100 == 0:
            print(f"Projected {i+1}/{len(pairs)} {split} pairs", flush=True)
    data = pad_records(records)
    if not all(torch.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite coefficient tensors")
    return dict(data=snapshot.identity, split=split, folded=folded, labels=labels, tensors=data)


def periodic_average(field, old, new):
    """Project a mapped periodic field onto periodicity of a possibly unrelated new cell.

    Translation by each new lattice vector permutes the old cell's image cosets.
    The orbit mean at each site equals averaging all its copies in a common supercell.
    """
    matrix = np.array(old["generation_matrix"])
    det = round(np.linalg.det(matrix))
    adj = np.rint(det * np.linalg.inv(matrix)).astype(int)
    steps = (adj @ np.array(new["generation_matrix"])).T % det
    orbit = {(0, 0, 0)}
    todo = list(orbit)
    while todo:
        point = todo.pop()
        for step in steps:
            nxt = tuple((step + point) % det)
            if nxt not in orbit:
                orbit.add(nxt)
                todo.append(nxt)

    def labels(selection):
        return zip(selection["source_site"], np.asarray(selection["source_image"]) @ adj.T % det,
                   strict=True)

    lookup = {(i, *r): v for (i, r), v in zip(labels(old), field, strict=True)}
    return np.array([np.mean([lookup[(i, *((r + shift) % det))] for shift in sorted(orbit)], axis=0)
                     for i, r in labels(new)])
