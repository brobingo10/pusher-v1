"""Train/validation only. Never parse an out-of-split row from a mixed index."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from pusher_model.training_data import Snapshot
from pusher_selector.dataset import Release

ROOT = Path(__file__).resolve().parents[1]
_BASE = ROOT.parent.parent
_V1 = _BASE if (_BASE / "pusher_model/joint_flow.py").is_file() else ROOT.parent / "00_integration"
V1 = Path(os.environ.get("PUSHER_HOME", _V1)).resolve()
TACE = Path(os.environ.get("TACE_CHECKPOINT", V1 / "models/TACE-OAM-L.pt"))
RELEASE = Path(os.environ.get("PUSHER_RELEASE", V1.parent / "02_dataset_creation/releases/6345bb63e6f7f31c"))
MANIFEST = "dabf43432f77202a8622a087268860bd4d90dbc9843584ef1d112d71a99efc70"


def release(split: str, path: Path = RELEASE) -> Release:
    # Release checks a byte digest and parses only the requested partition.
    if split not in ("train", "validation"):
        raise ValueError("This study only uses train and validation")
    result = Release(path, split)
    if result.identity["manifest_sha256"] != MANIFEST:
        raise ValueError("Expected the fixed v1.0 release")
    return result


def snapshot(r: Release) -> Snapshot:
    """Retain v1 index order for bitwise reproducibility of the training stream."""
    rows = list(r.rows("pairs"))
    for row in rows:
        pid = row["parent_id"]
        if (
            row["split"] != r.split
            or row["parent_dir"] != f"data/{pid}"
            or row["formula"] != r.ledger[pid]["formula"]
        ):
            raise ValueError("Inconsistent pair")
        r.verify_pair(row)
    return Snapshot(r.identity, {r.split: rows}, r.root)


def cohort(r: Release, name: str) -> list[str]:
    if r.split != "validation":
        raise ValueError("Expected validation ledger")
    groups = {
        "labeled": {"single", "multiple"},
        "multiple": {"multiple"},
        "unsolved": {"no_stable_daughter"},
    }
    return sorted(pid for pid, row in r.ledger.items() if row["state"] in groups[name])


def parent_order(seed, parents):
    """Prospective, outcome-independent execution order within a paired cohort."""
    return sorted(
        parents, key=lambda pid: hashlib.sha256(f"joint-physical-v1/{seed}/{pid}".encode()).digest()
    )
