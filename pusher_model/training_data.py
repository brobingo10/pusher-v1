"""Read a fixed Pusher TACE release, either locally or from a portable bundle."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np

from .daughter_physics import geometry_sha256
from .saddle_modes import catalog_from_arrays, prepare_mode_cell
from .tace_encoder import TACE_SHA256


INDICES = ("pairs", "nonnegative", "multiple", "multiple_nonnegative")


def _verified(path, digest):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError(f"Snapshot hash mismatch for {path}")
    return blob


def _splits(rows):
    """Guard family boundaries before opening any target or spectrum files."""
    seen, parents, formulas = set(), {}, {}
    splits = {name: [] for name in ("train", "validation", "test")}
    for row in rows:
        pid, split = row["parent_id"], row["split"]
        key = pid, row["branch"]
        if key in seen:
            raise ValueError(f"Repeated training pair {key}")
        seen.add(key)
        if (parents.setdefault(pid, split) != split
                or parents.setdefault(row.get("root_id", pid), split) != split
                or formulas.setdefault(row["formula"], split) != split):
            raise ValueError(f"Family crosses splits at {pid}")
        splits[split].append(row)
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Training and validation both require at least one family")
    return splits


@dataclass
class Snapshot:
    identity: dict
    splits: dict
    root: Path | zipfile.Path

    def pairs(self, split):
        """Reconstruct only the requested parents, preserving the archived generation cells."""
        @lru_cache(maxsize=2)
        def catalog(directory, parent_sha, spectrum, spectrum_sha):
            folder = self.root / directory
            parent = json.loads(_verified(folder / "parent.json", parent_sha))
            with np.load(BytesIO(_verified(folder / spectrum, spectrum_sha)), allow_pickle=False) as arrays:
                modes = catalog_from_arrays(parent["geometry"], arrays)
            return parent, modes

        for row in self.splits[split]:
            parent, modes = catalog(row["parent_dir"], row["condition_sha256"],
                                    row["spectrum"], row["spectrum_sha256"])
            cell = prepare_mode_cell(parent, modes, mode_indices=row["selection"]["mode_ids"], max_sites=48)
            geometry = cell.conditioning["geometry"]
            daughter = row["daughter"]
            evidence = self.root / row["parent_dir"] / row["branch"] / "verification.json"
            if (json.loads(_verified(evidence, row["verification_sha256"]))["decision"] != "qualified"
                    or cell.selection != row["selection"] or geometry_sha256(daughter) != row["daughter_sha256"]
                    or any(geometry[k] != daughter[k] for k in ("species", "lattice_columns_angstrom"))):
                raise ValueError(f"Incompatible target for {row['parent_id']} / {row['branch']}")
            target = cell._internal_displacement(daughter["fractional_coordinates"])
            center = np.average(target, axis=0, weights=cell.root_masses**2)
            if not np.isfinite(target).all() or np.linalg.norm(center) > 1e-8:
                raise ValueError(f"Invalid internal displacement for {row['parent_id']}")
            yield row, cell, target


@contextmanager
def open_snapshot(path, index="pairs"):
    """Resolve the rolling symlink once and record the exact training index and protocol."""
    path = Path(path).resolve(strict=True)
    if index not in INDICES:
        raise ValueError(f"Unknown training index {index!r}")
    archive = zipfile.ZipFile(path) if path.is_file() else None
    try:
        if archive:
            root = zipfile.Path(archive)
            directory = root / "index"
            tag = json.loads((root / "features.json").read_bytes())["snapshot"]
        else:
            root, directory, tag = path.parent.parent, path, path.name
        manifest = (directory / "manifest.json").read_bytes()
        meta = json.loads(manifest)
        if meta["format"] != "pusher-tace-v1" or meta["physics"]["checkpoint_sha256"] != TACE_SHA256:
            raise ValueError("Expected a Pusher snapshot labeled by the pinned TACE-OAM-L model")
        name = index + ".jsonl"
        digest = meta["hashes"][name]
        splits = _splits(map(json.loads, _verified(directory / name, digest).splitlines()))
        counts = {}
        for split, rows in splits.items():
            sizes = Counter(r["parent_id"] for r in rows)
            counts[split] = dict(pairs=len(rows), parents=len(sizes),
                                 multiple_parents=sum(n > 1 for n in sizes.values()))
        identity = dict(snapshot=tag, manifest_sha256=sha256(manifest).hexdigest(), index=name,
                        index_sha256=digest, physics=meta["physics"], counts=counts)
        yield Snapshot(identity, splits, root)
    finally:
        if archive:
            archive.close()


def parent_catalogs(snapshot, folder):
    from .saddle_modes import read_mode_catalog
    if isinstance(snapshot.root, zipfile.Path):
        raise ValueError("Scheduled scoring requires a local release with primary spectra")
    manifest = json.loads(_verified(folder / "manifest.json", snapshot.identity["manifest_sha256"]))
    ledger = _verified(folder / "ledger.jsonl", manifest["hashes"]["ledger.jsonl"])
    wanted = {r["parent_id"] for r in snapshot.splits["validation"]}
    for row in map(json.loads, ledger.splitlines()):
        pid = row["parent_id"]
        if pid not in wanted:
            continue
        if row["split"] != "validation":
            raise ValueError("Unexpected validation split")
        d = snapshot.root / "data" / pid
        screen = json.loads(_verified(d / "screen.json", row["screen_sha256"]))
        parent = json.loads(_verified(d / "parent.json", screen["condition_sha256"]))
        cat = read_mode_catalog(d / "spectrum.npz", parent["geometry"], expected_sha256=screen["spectrum_sha256"])
        yield pid, dict(parent, ifc_graph=None), cat
