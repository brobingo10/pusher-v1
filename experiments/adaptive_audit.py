"""Check production decisions against the 14_compare_supercell archive without altering it."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from pusher.artifacts import load, save, sha
from pusher.mesh import decide
from pusher.physics import POLICY, qualify
from pusher.reduction import verification_record
from pusher.replay import replay


def rows(study, name):
    with (study / "results" / name).open() as f:
        yield from csv.DictReader(f)


def check_parent(folder, row):
    path = folder / "screen.json"
    screen = load(path)
    if sha(path) != row["receipt"] or load(folder / "protocol.json") != POLICY:
        raise ValueError(f"Changed parent evidence at {folder}")
    decision, reason = screen["decision"], screen["reason"]
    if screen["cells"]:
        if [c["force_cell"] for c in screen["cells"]] != [3, 4]:
            raise ValueError(f"Incomplete screen at {folder}")
        if decide(screen["cells"], "parent", POLICY) != (decision, reason):
            raise ValueError(f"Parent decision changed at {folder}")
    label = "admit" if decision == "qualified" else decision
    if (label, reason) != (row["baseline"], row["baseline_reason"]):
        raise ValueError(f"Parent archive mismatch at {folder}")
    return label


def adaptive_outcome(folder, geometry):
    """Reapply the adaptive schedule to frozen measurements in an isolated directory."""
    with TemporaryDirectory() as temp:
        return _evaluate(folder.resolve(), geometry, Path(temp))


def _evaluate(folder, geometry, work):
    original = folder / "verification.json"
    for name in ("relaxed.json", "reduction.json"):
        if (folder / name).is_file():
            (work / name).symlink_to(folder / name)
    rec = verification_record(work)
    if rec["geometry_sha256"] != geometry:
        raise ValueError(f"Changed verification geometry at {folder}")

    def collect(out, record, calc, *, sizes):
        # Make only requested cells available. The regular cell reader checks the
        # raw and baseline digests and reconstructs any failed Γ test.
        for k in sizes:
            dest = out / f"fc{k}"
            dest.mkdir()
            for name in ("identity.json", "measurement.json", "baseline.npz", "raw.npz"):
                source = folder / dest.name / name
                if source.is_file():
                    (dest / name).symlink_to(source)

    result = qualify(rec, None, work, "target", collect=collect)
    used4 = (work / "fc4").exists()
    if used4:
        # Two-cell receipts must be unchanged. Reuse the corresponding independent
        # direct replay (including its translation quarantine) on this path.
        old = load(original)
        for key in ("decision", "reason", "cells", "completed_cells"):
            if old.get(key) != result.get(key):
                raise ValueError(f"Changed {key} at {folder}")
        check = load(folder / "replay.json")
    else:
        save(work / "verification.json", result)
        check = replay(work, adaptive=True, quarantine=True)
    label, reason = result["decision"], result["reason"]
    if check and check.get("reason") == "ambiguous_direct_gamma":
        label, reason = check["decision"], check["reason"]
    elif label == "qualified":
        minima = [m["minimum_frequency_thz"] for c in result["cells"] for m in (c["half_mesh"], c)]
        if len(minima) != 4 or not check["full_grid"] or check["decision"] != label:
            raise ValueError(f"Incomplete qualified evidence at {folder}")
        label = "strict" if min(minima) >= 0 else "tolerance_only"

    return label, reason, used4


def audit(study):
    parents, daughters, changes = Counter(), Counter(), Counter()
    skipped = 0
    for row in rows(study, "parents.csv"):
        parents[check_parent(study / row["folder"], row)] += 1
    for row in rows(study, "daughters.csv"):
        folder = study / row["folder"]
        if sha(folder / "verification.json") != row["receipt"]:
            raise ValueError(f"Changed daughter receipt at {folder}")
        label, reason, used4 = adaptive_outcome(folder, row["geometry"])
        if used4 != (row["adaptive_use4"] == "1"):
            raise ValueError(f"Wrong force-cell request at {folder}")
        if (label, reason) != (row["adaptive"], row["adaptive_reason"]):
            raise ValueError(f"Adaptive decision mismatch at {folder}")
        if label != row["baseline"] and (used4 or {label, row["baseline"]} & {"strict", "tolerance_only"}):
            raise ValueError(f"Classification mismatch at {folder}")
        skipped += not used4
        daughters[label] += 1
        if label != row["baseline"]:
            changes[f"{row['baseline']} to {label}"] += 1
    if (parents.total(), daughters.total()) != (3705, 404):
        raise ValueError("Incomplete study tables")
    return {"parents": parents, "daughters": daughters, "skipped": skipped, "changed_diagnoses": changes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    print(json.dumps(audit(parser.parse_args().study.resolve()), indent=2))
