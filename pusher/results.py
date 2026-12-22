"""Human-readable views of the full-precision run evidence."""

import csv
import io
import platform
from pathlib import Path

from . import __version__
from .artifacts import exclusive, load, save, serialize, sha
from .progress import track


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    serialize(path, lambda f: f.write(stream.getvalue().encode()))


def _row(name, rec, status, reason, delta, minima, *, original=None, stem=None):
    symmetry = rec.get("symmetry") or {}
    n = len(rec["geometry"]["species"])
    columns = ("fc3_16_thz", "fc3_32_thz", "fc4_16_thz", "fc4_32_thz")
    if len(minima) not in ((0, 2) if status == "fc3_veto" else (0, 4)):
        raise ValueError(f"Unexpected number of phonon minima for {name}")
    return dict(
        structure=name,
        space_group=symmetry.get("symbol"),
        space_group_number=symmetry.get("number"),
        atoms=n,
        original_atoms=original or n,
        delta_mev_atom=delta,
        min_frequency_thz=min(minima, default=None),
        stability=status,
        reason=reason,
        **dict(zip(columns, minima + [None] * (len(columns) - len(minima)), strict=True)),
        cif=stem + ".cif" if stem else None,
        poscar=("parent/POSCAR" if name == "parent" else stem + ".POSCAR") if stem else None,
        phonons=None,
    )


def _parent(out):
    folder = out / "parent"
    screen = load(folder / "screen.json")
    if (folder / "relaxed.json").exists():
        rec = load(folder / "relaxed.json")
    else:
        # Imported screens have only a conditioning geometry and spectrum.
        from .physics import atoms, symmetry

        geometry = load(folder / "parent.json")["geometry"]
        rec = dict(geometry=geometry, symmetry=symmetry(atoms(geometry)))
    minima = [level["minimum_frequency_thz"] for c in screen["cells"] for level in (c["half_mesh"], c)]
    status = "unstable" if screen["decision"] == "qualified" else screen["decision"]
    return _row("parent", rec, status, screen["reason"], 0.0, minima, stem="parent/parent"), rec


def _attempt(out, attempt, group):
    i = attempt["draw"]
    folder = out / "evaluation" / str(i)
    if sha(folder / "relaxed.json") != attempt["relaxed_sha256"]:
        raise ValueError(f"Changed relaxation evidence at {folder}")
    rec = load(folder / "relaxed.json")
    if "reduction_sha256" in attempt:
        if sha(folder / "reduction.json") != attempt["reduction_sha256"]:
            raise ValueError(f"Changed reduction evidence at {folder}")
        rec = load(folder / "reduction.json").get("primitive", rec)
    if rec["geometry_sha256"] != attempt["geometry_sha256"]:
        raise ValueError(f"Geometry disagrees with report at {folder}")
    status = reason = attempt["status"]
    minima = []
    stem = None
    if group and group["rep"] != i:
        status, reason = "duplicate", f"draw-{group['rep'] + 1:03d}"
    elif group:
        minima = group["minima_thz"]
        reason = group["reason"]
        if group.get("skipped_force_cells"):
            status = "fc3_veto"
        elif group["decision"] == "qualified":
            status = "stable" if group["strict"] else "tolerance_only"
            stem = f"{status}/daughter-{i + 1:03d}"
        elif group["decision"] == "real_space_instability":
            status = "unstable"
    row = _row(
        f"draw-{i + 1:03d}",
        rec,
        status,
        reason,
        attempt["relaxed_mev_atom"],
        minima,
        original=attempt["sites"],
        stem=stem,
    )
    return row, rec


def _records(out, report):
    yield _parent(out)
    groups = {i: g for g in report["groups"] for i in g["members"]}
    for attempt in report["attempts"]:
        yield _attempt(out, attempt, groups.get(attempt["draw"]))


def _summary(out, report, rows):
    result = dict(run=str(out), state="complete", counts=report["counts"], reason=report["reason"], rows=rows)
    if "supercell_budget" in report:
        result["supercell_budget"] = report["supercell_budget"]
    if (out / "extra-q.json").is_file():
        extra = load(out / "extra-q.json")
        if extra["report_sha256"] != sha(out / "report.json"):
            raise ValueError("Extra probes belong to another report")
        result["extra_q"] = extra
    return result


def _digests(out):
    manifest = out / "manifest.json"
    return load(manifest)["sha256"] if manifest.is_file() else None


def changed_exports(out, digests=None):
    """Return repairable exports with bad digests. Never re-sign changed calculation inputs."""
    if digests is None:
        digests = _digests(out) or {}
    root = out.resolve()
    changed = set()
    for name, digest in digests.items():
        path = out / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Manifest entry outside the run directory: {name}")
        if path.is_file() and sha(path) == digest:
            continue
        if (
            name in ("summary.csv", "parent/POSCAR", "parent/parent.cif")
            or (name.startswith(("stable/", "tolerance_only/")) and name.endswith((".cif", ".POSCAR")))
            or (name.startswith("phonons/") and name.endswith(".png"))
        ):
            changed.add(name)
        else:
            raise ValueError(f"{name} changed since export. Check the original calculation evidence.")
    return changed


def summary(out):
    """Inspect a run without loading a model, replaying it or writing to it."""
    out = Path(out)
    if not (out / "plan.json").is_file():
        raise ValueError(f"{out} is not a Pusher run. Expected plan.json or batch.json.")
    if not (out / "report.json").is_file():
        if (out / "receipt.json").is_file():
            batch = load(out / "draws.json")
            state = (
                "incomplete evaluation"
                if (out / "evaluation/inputs.json").exists()
                else "awaiting evaluation"
            )
            return dict(
                run=str(out),
                state=state,
                proposed=len(batch["draws"]),
                reason=batch["reason"],
                supercell_budget=batch.get("supercell_budget"),
            )
        return dict(run=str(out), state="incomplete sampling")
    digests = _digests(out)
    if digests is not None:
        for name in ("plan.json", "report.json", "parent/screen.json", "parent/relaxed.json"):
            if name in digests and sha(out / name) != digests[name]:
                raise ValueError(f"{name} changed since export. Check the evidence with pusher verify.")
    report = load(out / "report.json")
    if report["receipt_sha256"] != sha(out / "receipt.json"):
        raise ValueError("Report belongs to another run")
    rows = [row for row, _ in _records(out, report)]
    for row in rows:
        plot = f"phonons/{row['structure']}.png"
        if (digests is None or plot in digests) and (out / plot).is_file():
            row["phonons"] = plot
        for key in ("poscar", "cif"):
            if row[key] and not (out / row[key]).is_file():
                row[key] = None
    return _summary(out, report, rows)


def _structures(out, row, rec, changed):
    from ase.io import write

    from .physics import atoms
    from .structures import write_cif

    if row["cif"]:
        # The Python API already writes raw-parent and verified daughter CIFs.
        if row["cif"] in changed or not (out / row["cif"]).is_file():
            write_cif(out / row["cif"], rec["geometry"])
        data = io.StringIO()
        write(data, atoms(rec["geometry"]), format="vasp", direct=True, sort=True, vasp5=True)
        text = "".join(line.rstrip() + "\n" for line in data.getvalue().splitlines())
        serialize(out / row["poscar"], lambda f: f.write(text.encode()))


def publish(out, report, *, plots=True):
    """Write derived files under the same exclusive lock as generation."""
    with exclusive(out):
        if load(out / "report.json") != report:
            raise ValueError("Report changed before export")
        prior = _digests(out) or {}
        changed = changed_exports(out, prior)
        records = list(_records(out, report))
        rows = []
        for i, (row, rec) in enumerate(track(records, "Exporting structures and results")):
            rows.append(row)
            _structures(out, row, rec, changed)
            plot = f"phonons/{row['structure']}.png"
            if plots and row["min_frequency_thz"] is not None:
                from .plot import plot_phonons

                folder = (
                    out / "parent" if not i else out / "evaluation" / str(report["attempts"][i - 1]["draw"])
                )
                plot_phonons(folder, rec, row, out / plot)
                row["phonons"] = plot
            elif plot in prior and plot not in changed:
                row["phonons"] = plot
        write_csv(out / "summary.csv", rows)
        paths = [
            "plan.json",
            "resources.json",
            "receipt.json",
            "report.json",
            "summary.csv",
            "parent/screen.json",
            "parent/protocol.json",
            "parent/relaxed.json",
            "draws.json",
            "evaluation/inputs.json",
            "evaluation/summary.json",
        ]
        paths.extend(d["record"] for d in report["daughters"] + report.get("tolerance_only", []))
        paths.extend(str(p.relative_to(out)) for p in (out / "input").glob("*"))
        paths.extend(row[k] for row in rows for k in ("cif", "poscar", "phonons") if row[k])
        save(
            out / "manifest.json",
            dict(
                pusher=__version__,
                python=platform.python_version(),
                platform=platform.platform(),
                sha256={p: sha(out / p) for p in paths if (out / p).is_file()},
            ),
        )
        return _summary(out, report, rows)
