"""Signed soft-mode line scans for learning a flow to low-energy starting structures."""

from collections import Counter
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from .anharmonic import PROBE_SETTINGS, force_response, signed_forces
from .training_data import _verified


def initial_branch(branch):
    """A secondary Gamma search starts from the indicated sign of its original scan."""
    path, sign = branch.rsplit("/", 1)
    if sign.startswith("from-"):
        sign = sign.removeprefix("from-").split("-gamma-")[0]
    if sign not in ("plus", "minus"):
        raise ValueError(f"Unrecognized relaxation path {branch}")
    return path + "/" + sign


def training_probes(snapshot, release):
    """Use the frozen probe index, including unsuccessful searches, restricted to train."""
    index = snapshot.root / "index" if isinstance(snapshot.root, zipfile.Path) else Path(release).resolve()
    meta = json.loads(_verified(index / "manifest.json", snapshot.identity["manifest_sha256"]))
    digest = meta["hashes"]["probes.jsonl"]
    rows = []
    families = {r["parent_id"]: s for s, split in snapshot.splits.items() for r in split}
    formulas = {r["formula"]: s for s, split in snapshot.splits.items() for r in split}
    seen = set()
    for row in map(json.loads, _verified(index / "probes.jsonl", digest).splitlines()):
        split = row["split"]
        if (families.setdefault(row["parent_id"], split) != split or
                formulas.setdefault(row["formula"], split) != split or row["path"] in seen):
            raise ValueError(f"Invalid probe split or repeated path at {row['path']}")
        seen.add(row["path"])
        if split == "train":
            rows.append(row)
    if not rows:
        raise ValueError("The snapshot has no training probes")
    return rows, digest


def target_radius(amplitudes, energies, fraction):
    """First crossing of a fraction of the observed well depth, interpolating in r²."""
    a = np.asarray(amplitudes, dtype=float)
    e = np.asarray(energies, dtype=float)
    if not (0 < fraction <= 1 and np.isfinite(a).all() and np.isfinite(e).all()
            and np.all(a > 0) and np.all(np.diff(a) > 0) and a.shape == e.shape):
        raise ValueError("Expected an ordered finite scan and a fraction in (0, 1]")
    if e.min() >= 0:
        # A failed signed scan only supports a small perturbation near the saddle.
        return float(a[0])
    threshold = fraction * e.min()
    i = int(np.flatnonzero(e <= threshold)[0])
    r0, e0 = (a[i-1], e[i-1]) if i else (0., 0.)
    weight = (threshold - e0) / (e[i] - e0)
    return float(np.sqrt(r0**2 + weight * (a[i]**2 - r0**2)))


def _scans(root, rows):
    if isinstance(root, zipfile.Path):
        # Portable bundles store the two JSON payloads together, in index order.
        wanted = iter(rows)
        with (root / "anharmonic.jsonl").open("rb") as stream:
            for item in map(json.loads, stream):
                if item["split"] != "train":
                    continue
                row = next(wanted, None)
                info = item.pop("direction")
                scan = {k: item.pop(k) for k in ("samples", "force_fit")}
                if item != row:
                    raise ValueError("Probe bundle does not match the pinned index")
                for name, obj in (("direction", info), ("probes", scan)):
                    raw = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
                    if sha256(raw).hexdigest() != row[name + "_sha256"]:
                        raise ValueError(f"Changed {name} record at {row['path']}")
                yield row, info, scan["samples"]
        if next(wanted, None) is not None:
            raise ValueError("Missing training probes in bundle")
        return
    for row in rows:
        folder = root / row["path"]
        info = json.loads(_verified(folder / "direction.json", row["direction_sha256"]))
        probes = json.loads(_verified(folder / "probes.json", row["probes_sha256"]))["samples"]
        yield row, info, probes


@torch.no_grad()
def prepare_probes(encoder, snapshot, release, device, fraction, *, with_forces=False):
    """Encode each base cell once and lift scalar site descriptors by the archived site map."""
    if any("lineage" in row for row in snapshot.splits["train"]):
        raise ValueError("Use the signed probe-view release for scan training on a recursive dataset")
    rows, digest = training_probes(snapshot, release)
    parents = {r["parent_id"]: (r["parent_dir"], r["condition_sha256"]) for r in rows}
    labels = {(r["parent_id"], initial_branch(r["branch"]), r["direction_sha256"])
              for r in snapshot.splits["train"]}
    cache = {}
    for batch in batched(parents.items(), 8):
        geometries = [json.loads(_verified(snapshot.root / folder / "parent.json", sha))["geometry"]
                      for _, (folder, sha) in batch]
        values = encoder(encoder.prepare(geometries).to(device)).cpu()
        chunks = values.split([len(g["species"]) for g in geometries])
        for (pid, _), descriptors in zip(batch, chunks, strict=True):
            cache[pid] = descriptors
        if len(cache) % 200 == 0 or len(cache) == len(parents):
            print(f"Encoded {len(cache)}/{len(parents)} training parents", flush=True)

    counts = Counter(r["parent_id"] for r in rows)
    arrays = []
    measurements = []
    hits = 0
    for row, info, probes in _scans(snapshot.root, rows):
        pid = row["parent_id"]
        if (row["parent_dir"], row["condition_sha256"]) != parents[pid]:
            raise ValueError(f"Inconsistent training parent for {pid}")
        ids = info["selection"]["source_site"]
        direction = np.array(info["unit_rms_field"])
        mass = np.array(info["masses_amu"])
        power = (direction**2).sum(axis=1)
        if (len(cache[pid]) != row["n"] or len(ids) != len(mass) or direction.shape != (len(ids), 3)
                or not np.isclose(power.mean(), 1., atol=1.e-6) or len(probes) != 9
                or info["selection"]["mode_ids"] != row["mode_ids"]
                or not info["harmonic_curvature_ev_a2"] < 0):
            raise ValueError(f"Invalid mode or probes at {row['path']}")
        site = cache[pid][ids].numpy()
        stiffness = -info["harmonic_curvature_ev_a2"] / len(ids)
        active = (site * power[:, None]).mean(axis=0)
        # Positive curvature magnitude, effective mass and participation moments.
        moments = [stiffness, np.mean(power * mass), np.mean(power**2), power.max()]
        strength = np.log(np.maximum(moments, 1.e-6))
        force = probes[0]["projected_force_ev_a"] / len(ids)
        if with_forces:
            a, plus, minus = signed_forces(probes, len(ids))
            # The two examples below use -v and +v, in that order. For -v,
            # swap the displaced geometries and negate every projected force.
            measurements.extend([(a, stiffness, -force, -minus, -plus),
                                 (a, stiffness, force, plus, minus)])
        for sign, label in ((-1, "minus"), (1, "plus")):
            scan = sorted((abs(p["amplitude_A"]), p["delta_energy_ev"]) for p in probes
                          if p["amplitude_A"] * sign > 0)
            if len(scan) != 4:
                raise ValueError("Missing signed probe")
            radius = target_radius(*zip(*scan), fraction)
            branch = row["path"].rsplit("/", 1)[1] + "/" + label
            accepted = (pid, branch, row["direction_sha256"]) in labels
            hits += int(accepted)
            weight = (1 + 2 * accepted) / counts[pid]
            arrays.append(np.r_[site.mean(0), active, strength, np.arcsinh(sign * force / 1.e-4),
                                len(row["mode_ids"]), radius, weight])
    values = torch.tensor(np.stack(arrays), dtype=torch.float32)
    if with_forces:
        response = force_response(*torch.tensor(measurements, dtype=torch.float64).T)
        values = torch.cat((values[:, :-3], response.float(), values[:, -3:]), dim=1)
    if hits != len(labels) or not torch.isfinite(values).all():
        raise ValueError(f"Unmatched training branch or nonfinite probe data ({hits}/{len(labels)})")
    meta = dict(index_sha256=digest, paths=len(rows), parents=len(parents), signed_scans=len(values),
                accepted_paths=hits, accepted_pairs=len(snapshot.splits["train"]), target_depth_fraction=fraction)
    if with_forces:
        meta["force_response"] = PROBE_SETTINGS
    return values, meta
