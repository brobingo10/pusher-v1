"""Read a pinned local release through a train/validation-only interface."""
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from pusher_model import FREQUENCY_FLOOR_THZ
from pusher_model.daughter_physics import geometry_sha256
from pusher_model.saddle_modes import read_mode_catalog
from pusher_model.tace_encoder import TACE_SHA256

from .catalog import THZ


def checked_json(path, digest):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Digest mismatch at {path}")
    return json.loads(raw)


def _partition(path, digest, split):
    """Hash the shared index as bytes. Only decode rows of the selected split."""
    if split not in ("train", "validation"):
        raise ValueError("Only train and validation are available")
    tag = re.compile(rb'"split"\s*:\s*"' + split.encode() + rb'"')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Wrong release index {path}")
    for line in raw.splitlines():
        if tag.search(line):
            row = json.loads(line)
            if row["split"] != split:
                raise ValueError("Invalid split tag")
            yield row


class ParentRecords:
    """Allow a worker to access only parents in its own ledger subset."""
    def __init__(self, root, split, ledger):
        if split not in ("train", "validation") or any(e["split"] != split for e in ledger.values()):
            raise ValueError("Invalid partition")
        self.root, self.split, self.ledger = root, split, ledger

    def folder(self, pid):
        if pid not in self.ledger:
            raise ValueError("Outside the requested partition")
        return self.root / "data" / pid

    def parent(self, pid):
        folder = self.folder(pid)
        screen = checked_json(folder / "screen.json", self.ledger[pid]["screen_sha256"])
        if screen["decision"] != "qualified":
            raise ValueError(f"Expected a qualified saddle at {pid}")
        parent = checked_json(folder / "parent.json", screen["condition_sha256"])
        catalog = read_mode_catalog(folder / "spectrum.npz", parent["geometry"],
                                    expected_sha256=screen["spectrum_sha256"])
        return parent, catalog, screen

    def verify_pair(self, row):
        pid = row["parent_id"]
        if row["split"] != self.split or not re.fullmatch(r"path-\d+/(?:from-\w+-gamma-)?(?:plus|minus)",
                                                          row["branch"]):
            raise ValueError("Invalid split or target path")
        path = self.folder(pid) / row["branch"] / "verification.json"
        evidence = checked_json(path, row["verification_sha256"])
        minima = [m["minimum_frequency_thz"] for c in evidence["cells"] for m in (c, c["half_mesh"])]
        if (geometry_sha256(row["daughter"]) != row["daughter_sha256"]
                or evidence["decision"] != "qualified" or len(minima) != 4
                or min(minima) < FREQUENCY_FLOOR_THZ or (min(minima) >= 0) != row["nonnegative"]):
            raise ValueError(f"Unverified daughter at {path}")


class Release(ParentRecords):
    def __init__(self, directory, split):
        if split not in ("train", "validation"):
            raise ValueError("Only train and validation are available")
        self.directory = Path(directory).resolve(strict=True)
        self.root = self.directory.parent.parent
        raw = (self.directory / "manifest.json").read_bytes()
        meta = json.loads(raw)
        self.split = split
        self.hashes = meta["hashes"]
        physics = meta["physics"]
        if (meta["format"] != "pusher-tace-v1" or physics["checkpoint_sha256"] != TACE_SHA256
                or physics["unit_frequency_factor_thz"] != THZ or physics["conditioning_grid"] != 8
                or physics["frequency_floor_thz"] != FREQUENCY_FLOOR_THZ):
            raise ValueError("Expected the pinned TACE-OAM-L parent convention")
        self.identity = dict(snapshot=self.directory.name, manifest_sha256=sha256(raw).hexdigest(),
                             index="pairs.jsonl", index_sha256=self.hashes["pairs.jsonl"], physics=physics)
        self.ledger = {}
        for entry in self.rows("ledger"):
            pid = entry["parent_id"]
            if pid in self.ledger or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", pid):
                raise ValueError(f"Invalid or duplicate parent ID {pid}")
            self.ledger[pid] = entry

    def rows(self, name):
        path = self.directory / (name + ".jsonl")
        yield from _partition(path, self.hashes[path.name], self.split)

    def grouped(self, name):
        grouped = defaultdict(list)
        for row in self.rows(name):
            pid = row["parent_id"]
            if (row["formula"] != self.ledger[pid]["formula"]
                    or row.get("parent_dir", "data/"+pid) != "data/"+pid):
                raise ValueError(f"Bad parent or formula for {pid}")
            grouped[pid].append(row)
        return dict(grouped)
