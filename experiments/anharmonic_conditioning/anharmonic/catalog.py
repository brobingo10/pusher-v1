"""Export strict, replayed structures in the study's pooled discovery order."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from pusher.artifacts import load, serialize, sha
from pusher_model.release_geometry import _Geometries

from .analysis import correspondence, distinct, write_csv
from .data import ROOT

README = """# Pusher validation daughters

Each catalog row is the first occurrence of a distinct strict representative
within one arm and parent, following the seed and group order in the study.
Matched arms are kept separately. The paired directory is one maximum
one-to-one structure matching. An empty field means unassigned. The archived
column marks a match to any label for this parent in the frozen release.
Parents in the previously unsolved cohort have no such labels.
The other_candidates column lists all geometrically equivalent checked
representatives in the other arm, including non-strict decisions. Matching
uses the original structure tolerances. A distinct strict hit in one arm
can match an inconclusive or unstable candidate in the other.

Each directory contains the full-precision relaxed structure and forces,
a CIF for visualization, the v1 endpoint decision and its independent replay.
Use relaxed.json for coordinates, with lattice vectors stored as columns.
Counts are specific to the TACE potential and Pusher's finite-grid definition.
Strict requires qualification and nonnegative signed frequencies on both
16³ and 32³ meshes for both 3³ and 4³ force cells after excluding the three
Γ translations. The separate off-grid audit can find additional instabilities.
It never changes inclusion. Inspect offgrid_min_thz before reusing any entry.
The occurrences column lists every independently tested strict representative
assigned to this group, including the exported one. The worst and best audit
frequencies range over those representatives and can differ in sign.

The signed force arrays, trajectories and sampling receipts are kept in
the study's local results tree. The ZIP contains summaries and coordinates.
See NOTICE.md for the source data and models.
"""


def index(path, column):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    out = {(x["parent"], int(x["seed"]), x["arm"], int(x[column])): x for x in rows}
    if len(out) != len(rows):
        raise ValueError(f"Duplicate index in {path}")
    return out


def write_zip(path, files):
    """Fixed order, mode and timestamp for reproducible portable results."""
    checksums = "".join(
        f"{hashlib.sha256(blob).hexdigest()}  {name}\n" for name, blob in sorted(files.items())
    )

    def write(stream):
        with ZipFile(stream, mode="w") as z:
            for name, blob in sorted({**files, "SHA256SUMS": checksums.encode()}.items()):
                info = ZipInfo(name)
                info.external_attr = 0o100644 << 16
                z.writestr(info, blob, compress_type=ZIP_DEFLATED)

    serialize(path, write)
    with ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError("Archive integrity check failed")


def repeat_audits(keys, occurrences, matcher):
    """Attribute repeat observations to the first compatible canonical geometry."""
    groups = defaultdict(list)
    for entry in occurrences:
        key = next(k for k in keys if matcher.same(k, entry["geometry_sha256"]))
        groups[key].append(entry)
    return {
        key: dict(
            occurrences=" ".join(f"s{x['seed']}-draw{x['rep']}" for x in group),
            strict_observations=len(group),
            nonnegative_observations=sum(float(x["offgrid_min_thz"]) >= 0 for x in group),
            worst_audit_thz=min(float(x["offgrid_min_thz"]) for x in group),
            best_audit_thz=max(float(x["offgrid_min_thz"]) for x in group),
        )
        for key, group in groups.items()
    }


def collect(root, row, arm, matcher, representatives, offgrid, candidates):
    pid, seed = row["parent"], row["seed"]
    folder = root / arm / f"s{seed}" / pid
    if load(folder / "cpu.json")["report_sha256"] != sha(folder / "report.json"):
        raise ValueError("Physical summary has changed")
    report = load(folder / "report.json")
    for g in report["groups"]:
        i = g["rep"]
        check = load(folder / "evaluation" / str(i) / "relaxed.json")
        key = matcher.add(check["geometry"], g["geometry_sha256"])
        if key != representatives[pid, seed, arm, i]["geometry_sha256"]:
            raise ValueError("Changed candidate record")
        status = "strict" if g["strict"] else g["decision"]
        candidates.append((key, f"s{seed}-draw{i}/{status}"))
    daughters = [d for d in report["daughters"] if d["strict"]]
    if [d["geometry_sha256"] for d in daughters] != row["keys"][arm]["strict"]:
        raise ValueError("Unexpected strict daughter order")
    for d in daughters:
        i = d["rep"]
        evidence = folder / "evaluation" / str(i)
        paths = {
            "relaxed.json": evidence / "relaxed.json",
            "structure.cif": folder / d["cif"],
            "verification.json": evidence / "verification.json",
            "replay.json": evidence / "replay.json",
        }
        rep = representatives[pid, seed, arm, i]
        audit = offgrid.pop((pid, seed, arm, i))
        relaxed = load(paths["relaxed.json"])
        key = matcher.add(relaxed["geometry"], d["geometry_sha256"])
        if (
            key != rep["geometry_sha256"]
            or key != audit["geometry"]
            or load(folder / d["record"]) != relaxed
            or sha(paths["relaxed.json"]) != report["attempts"][i]["relaxed_sha256"]
            or sha(paths["verification.json"]) != rep["verification_sha256"]
            or not load(paths["replay.json"])["full_grid"]
            or min(d["minima_thz"]) != float(audit["original"])
            or min(d["minima_thz"]) < 0
            or rep["strict"] != "True"
        ):
            raise ValueError(f"Inconsistent strict evidence at {evidence}")
        entry = dict(
            parent=pid,
            formula=row["formula"],
            arm=arm,
            seed=seed,
            rep=i,
            directory=f"{arm}/{pid}/s{seed}-draw{i}",
            paired_directory="",
            archived=rep["archived"],
            sites=rep["sites"],
            geometry_sha256=key,
            delta_mev_atom=d["delta_mev_atom"],
            fmax_ev_a=d["fmax_ev_a"],
            fc3_q16=d["minima_thz"][0],
            fc3_q32=d["minima_thz"][1],
            fc4_q16=d["minima_thz"][2],
            fc4_q32=d["minima_thz"][3],
            offgrid_min_thz=audit["lowest"],
            offgrid_negative_both=audit["negative_both"],
            below_floor=audit["below_floor"],
            verification_sha256=rep["verification_sha256"],
        )
        yield key, entry, paths


def build(root, report):
    summary = load(report / "comparison.json")
    arms = summary["methods"]
    reps = index(report / "representatives.csv", "representative")
    offgrid = index(report / "offgrid.csv", "rep")
    groups = defaultdict(list)
    for row in load(report / "paired.json"):
        groups[row["parent"]].append(row)
    rows, files = [], {}
    counts = Counter()
    pooled = load(report / "pooled.json")
    if [g["parent"] for g in pooled] != list(groups):
        raise ValueError("Unexpected parent order")
    for combined in pooled:
        budgets = groups[combined["parent"]]
        if [r["seed"] for r in budgets] != summary["seeds"]:
            raise ValueError("Unexpected replicate order")
        matcher = _Geometries()
        keys, selected, candidates = {}, {}, defaultdict(list)
        for arm in arms:
            entries, occurrences = {}, []
            for row in budgets:
                for key, entry, paths in collect(root, row, arm, matcher, reps, offgrid, candidates[arm]):
                    entries.setdefault(key, (entry, paths))
                    occurrences.append(entry)
            keys[arm] = distinct(list(entries), matcher)
            audits = repeat_audits(keys[arm], occurrences, matcher)
            if len(keys[arm]) != combined[arm]["strict"]:
                raise ValueError("Pooled counts disagree")
            counts[arm] += len(keys[arm])
            selected[arm] = []
            for key in keys[arm]:
                entry, paths = entries[key]
                entry.update(audits[key])
                selected[arm].append(entry)
                rows.append(entry)
                for name, path in paths.items():
                    files[f"{entry['directory']}/{name}"] = path.read_bytes()
        left, right = arms
        for arm, other in ((left, right), (right, left)):
            for entry in selected[arm]:
                entry["other_candidates"] = " ".join(
                    tag for key, tag in candidates[other] if matcher.same(entry["geometry_sha256"], key)
                )
        matches = correspondence(keys[left], keys[right], matcher)
        if len(matches) != combined["overlap"]:
            raise ValueError("Pooled overlap disagrees")
        counts["paired"] += len(matches)
        for i, j in matches:
            a, b = selected[left][i], selected[right][j]
            a["paired_directory"], b["paired_directory"] = b["directory"], a["directory"]
    totals = summary["pooled_discovery"]
    if (
        offgrid
        or counts["paired"] != totals["strict_overlap"]
        or any(counts[arm] != totals["totals"][arm]["strict"] for arm in arms)
        or any(
            sum(r["strict_observations"] for r in rows if r["arm"] == arm)
            != summary["all_budgets"]["totals"][arm]["strict"]
            for arm in arms
        )
    ):
        raise ValueError("Catalog and reported study differ")
    write_csv(report / "catalog.csv", rows)
    files["catalog.csv"] = (report / "catalog.csv").read_bytes()
    files["NOTICE.md"] = (ROOT / "NOTICE.md").read_bytes()
    files["README.md"] = README.encode()
    files["comparison.json"] = (report / "comparison.json").read_bytes()
    write_zip(report / "daughters.zip", files)
    print(report, dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("results/labeled"))
    args = p.parse_args()
    build(args.root, args.report)
