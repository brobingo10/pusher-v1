"""Build a split-specific, verified cache of directly attempted actions and labels."""
import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pusher_model.mode_schedule import mode_schedule, select_modes
from pusher_model.saddle_modes import _real_basis, prepare_mode_cell

from .catalog import with_thirds
from .dataset import ParentRecords, Release, checked_json
from .space import Space, index

CACHE_FORMAT = "pusher-direct-v2"


@dataclass
class Family:
    pid: str
    formula: str
    space: Space
    primary: int
    baseline: tuple
    heuristic: list
    trials: list
    targets: list


def _target(row, parent, cat, space, ids):
    """Decompose the measured displacement only at observable wavevectors."""
    cell = prepare_mode_cell(dict(parent, ifc_graph=None), cat, mode_indices=ids, max_sites=48)
    sel = cell.selection
    geometry = cell.conditioning["geometry"]
    if (any(geometry[k] != row["daughter"][k] for k in ("species", "lattice_columns_angstrom"))
            or any(sel[k] != row["selection"][k] for k in ("source_site", "source_image",
                                                          "generation_matrix", "wrap_shift"))):
        raise ValueError("Changed daughter mapping")
    key = space.key(ids)
    field = cell._internal_displacement(row["daughter"]["fractional_coordinates"])
    y = (field * cell.root_masses[:, None]).reshape(-1)
    y /= np.linalg.norm(y)
    copies = np.asarray(sel["source_image"])[::space.n]
    folded = space.folded(key)
    bases = [_real_basis(cat.modes[i], cat.frac, copies)[0] for i in folded]
    # Orthogonal real character blocks on the old translation quotient.
    b = np.concatenate(bases, axis=1)
    if not np.allclose(b.T @ b, np.eye(b.shape[1]), rtol=0, atol=1e-5):
        raise ValueError("The archived folded bases are not orthonormal")
    powers = [float(np.sum((v.T @ y)**2)) for v in bases]
    if not np.isfinite(powers).all() or sum(powers) > 1 + 1.e-5:
        raise ValueError("Bad mass-weighted projections")
    return dict(branch=row["branch"], strict=row["nonnegative"], key=key, folded=folded,
                power=powers, images=copies.tolist(), field=y.reshape(index(key), -1).tolist())


def _family(args):
    directory, split, pid, ledger, probes, attempts, pairs = args
    release = ParentRecords(directory.parent.parent, split, {pid: ledger})
    parent, base, screen = release.parent(pid)
    cat = with_thirds(parent, base)
    space = Space.from_catalog(cat)
    lookup = {(wave, branches): i for i, (wave, branches) in enumerate(zip(space.waves, cat.branches, strict=True))}
    targets, paths, trials = [], {}, []
    by_path = {r["path"]: r for r in attempts}
    if len(by_path) != len(attempts):
        raise ValueError("Repeated attempt path")
    qualified = {row["branch"] for row in pairs}
    for a in attempts:
        rep = a.get("representative")
        if not re.fullmatch(r"path-\d+/(?:from-\w+-gamma-)?(?:plus|minus)", a["path"]):
            raise ValueError("Invalid attempt path")
        if rep is not None and (rep not in by_path or by_path[rep]["status"] != "representative"
                                or by_path[rep]["representative"] != rep):
            raise ValueError("Broken representative link")
        if a["status"] == "representative":
            evidence = checked_json(release.folder(pid) / a["path"] / "verification.json",
                                    a["verification_sha256"])
            if (evidence["decision"] == "qualified") != (a["path"] in qualified):
                raise ValueError("Representative outcome differs from the target list")
    for row in pairs:
        release.verify_pair(row)
        a = by_path[row["branch"]]
        if (a["status"] != "representative" or a["geometry_sha256"] != row["daughter_sha256"]
                or a["verification_sha256"] != row["verification_sha256"]
                or row["condition_sha256"] != screen["condition_sha256"]):
            raise ValueError("Attempt, verification and daughter disagree")
    reps = {r["branch"]: i+1 for i, r in enumerate(pairs)}
    if len(reps) != len(pairs):
        raise ValueError("Repeated representative")
    records = {r["path"]: r for r in attempts if "/from-" not in r["path"]}
    if len(records) != 2*len(probes):
        raise ValueError("Expected exactly two direct signed attempts per probe")
    for position, p in enumerate(probes):
        relative = Path(p["path"]).name
        if (not relative.startswith("path-") or not relative[5:].isdigit()
                or int(relative[5:]) != position
                or p["path"] != f"data/{pid}/{relative}" or p["condition_sha256"] != screen["condition_sha256"]):
            raise ValueError("Mismatched parent or probe path")
        meta = checked_json(release.folder(pid) / relative / "direction.json", p["direction_sha256"])
        sel = meta["selection"]
        ids = []
        for m in sel["modes"]:
            wave = (*m["q_numerator"], m["q_denominator"])
            j = lookup[wave, tuple(m["branch_indices"])]
            if (abs(space.depth[j] + m["frequency_thz"]) > 5.e-6 or space.rank[j] != m["folded_real_rank"]
                    or p["spectrum"] == "spectrum.npz" and j != m["mode_id"]):
                raise ValueError("Changed spectrum or eigenspace")
            ids.append(j)
        if (len(set(ids)) != len(ids) or sel["mode_ids"] != p["mode_ids"]
                or tuple(np.ravel(sel["generation_matrix"])) != space.key(ids)):
            raise ValueError("Bad scan cell or duplicate modes")
        paths[relative] = ids
        labels = []
        for sign in ("minus", "plus"):
            a = records.pop(f"{relative}/{sign}")
            rep = a.get("representative")
            if rep in reps and a["status"] not in ("duplicate", "representative"):
                raise ValueError("Successful trial lacks a group")
            labels.append(reps.get(rep, 0))
        # Search stage is a training stratum, never an inference feature.
        extra = p["kind"] in ("extend", "coupled", "thirds")
        trials.append(dict(ids=tuple(sorted(ids)), stage=int(extra), labels=labels))
    if records:
        raise ValueError("Unassigned direct trials")
    for row in pairs:
        relative = row["branch"].split("/")[0]
        probe = probes[int(relative[5:])]
        if any(probe[k] != row[k] for k in ("direction_sha256", "spectrum_sha256", "spectrum")):
            raise ValueError("Target does not belong to the specified probe")
        original = paths[relative]
        targets.append(_target(row, parent, cat, space, original))
    baseline = tuple(select_modes(base, 48))
    return Family(pid, ledger["formula_key"], space, len(base.modes), baseline,
                  mode_schedule(base, 4, 48), trials, targets)


def _encode(family):
    return json.dumps(asdict(family), default=lambda v: v.tolist(), allow_nan=False,
                      separators=(",", ":"))


def build(release, path, workers):
    probes, attempts, pairs = (release.grouped(n) for n in ("probes", "attempts", "pairs"))
    if set(probes) != set(attempts) or not set(pairs).issubset(probes):
        raise ValueError("Incomplete family indices")
    todo = [(release.directory, release.split, pid, release.ledger[pid], ps,
             attempts[pid], pairs.get(pid, [])) for pid, ps in probes.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    counts = Counter()
    header = dict(format=CACHE_FORMAT, data=release.identity, split=release.split, families=len(todo))
    with TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / "cache.gz"
        with gzip.open(tmp, "wb", compresslevel=2) as out, ProcessPoolExecutor(workers) as pool:
            raw = (json.dumps(header)+"\n").encode()
            digest = hashlib.sha256(raw)
            out.write(raw)
            for j, family in enumerate(pool.map(_family, todo), start=1):
                raw = (_encode(family)+"\n").encode()
                out.write(raw)
                digest.update(raw)
                labels = [a for t in family.trials for a in t["labels"]]
                counts.update(dict(attempts=len(labels), successful=sum(bool(a) for a in labels),
                                   targets=len(family.targets), direct_targets=len(set(labels)-{0}),
                                   primary_modes=family.primary, total_modes=len(family.space.waves)))
                if j % 100 == 0:
                    print(j, "of", len(todo), flush=True)
            out.write((json.dumps({"sha256": digest.hexdigest()})+"\n").encode())
        path.hardlink_to(tmp)
    print(header["split"], counts, flush=True)


def read(path, split):
    if split not in ("train", "validation"):
        raise ValueError("Unknown partition")
    with gzip.open(path, "rb") as stream:
        raw = stream.readline()
        header = json.loads(raw)
        digest = hashlib.sha256(raw)
        if header["format"] != CACHE_FORMAT or header["split"] != split:
            raise ValueError("Wrong cache format or split")
        families = []
        for _ in range(header["families"]):
            line = stream.readline()
            digest.update(line)
            row = json.loads(line)
            space = row.pop("space")
            space["waves"] = tuple(map(tuple, space["waves"]))
            for k in ("depth", "rank", "participation", "effective_mass", "peak"):
                space[k] = np.asarray(space[k])
            row["baseline"] = tuple(row["baseline"])
            row["heuristic"] = list(map(tuple, row["heuristic"]))
            for t in row["trials"]:
                t["ids"] = tuple(t["ids"])
            families.append(Family(space=Space(**space), **row))
        if json.loads(stream.readline()) != {"sha256": digest.hexdigest()} or stream.read(1):
            raise ValueError("Modified family cache")
    if len(families) != header["families"] or len({f.pid for f in families}) != len(families):
        raise ValueError("Incomplete cache or repeated parent")
    return header, families


def fold(family):
    return int(hashlib.sha256(family.formula.encode()).hexdigest(), 16) % 5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    build(Release(args.snapshot, args.split), args.out, args.workers)
