"""Audit portable reports and build the comparison table without Pusher or a GPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
COSTS = ("precheck_calls", "calls", "atom_calls", "stage_seconds")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def verify_manifest(z):
    data = z.read("SHA256SUMS").decode()
    manifest = {}
    for line in data.splitlines():
        key, name = line.split("  ", 1)
        if name in manifest or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unexpected manifest entry")
        manifest[name] = key
    if len(z.namelist()) != len(manifest) + 1 or set(z.namelist()) != {*manifest, "SHA256SUMS"}:
        raise ValueError("Archive members disagree with manifest")
    for name, key in manifest.items():
        if digest(z.read(name)) != key:
            raise ValueError(f"Archive digest error for {name}")


def read_table(folder, name):
    with (folder / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def check_model(*, refit=False):
    """Bind the published candidate to the full fit and the physical study."""
    directory = ROOT / "models"
    spec = json.loads((directory / "v1.1.json").read_bytes())
    audit = json.loads((REPORTS / "provenance.json").read_bytes())
    training = read_table(REPORTS, "training")
    selected = [
        r
        for r in training
        if r["split"] == "full"
        and r["variant"] == spec["variant"]
        and int(r["seed"]) == spec["training_seed"]
    ]
    if len(selected) != 1 or len(training) != audit["training"]["fits"]:
        raise ValueError("Incomplete training evidence")
    fit = selected[0]
    weights = digest((directory / "joint-pes.pt").read_bytes())
    if (
        spec["checkpoint"] != "joint-pes.pt"
        or (not refit and weights != spec["sha256"])
        or weights != audit["local_models"]["pes"]
        or weights != fit["sha256"]
        or spec["parameters"] != int(fit["parameters"])
        or spec["training_views"] != int(fit["train_views"])
        or spec["manifest_sha256"] != audit["release"]["manifest_sha256"]
        or spec["selector_sha256"] != audit["selector"]
        or spec["tace_sha256"] != audit["tace"]
        or digest((ROOT / "features/train-probes.pt").read_bytes()) != audit["training"]["supplement_sha256"]
    ):
        raise ValueError("Publication and audited training inputs disagree")
    print("Local refit" if refit else spec["version"], spec["checkpoint"], "matches training and proposals")
    return {**audit["local_models"], "v1": audit["shipped_joint"], "quartic": audit["shipped_joint"]}


def check_catalog(folder, comp):
    rows = read_table(folder, "catalog")
    paired = {r["directory"]: r["paired_directory"] for r in rows}
    if len(rows) != len(paired):
        raise ValueError("Duplicate structure paths")
    for r in rows:
        key = r["directory"]
        other = paired[key]
        if other and (paired[other] != key or other.split("/")[1] != r["parent"]):
            raise ValueError("Inconsistent cross-arm match")
        minima = [float(r[f"fc{n}_q{m}"]) for n in (3, 4) for m in (16, 32)]
        if not all(math.isfinite(x) and x >= 0 for x in minima):
            raise ValueError(f"Non-strict catalog entry at {key}")
    for arm in comp["methods"]:
        entries = [r for r in rows if r["arm"] == arm]
        if (
            len(entries) != comp["pooled_discovery"]["totals"][arm]["strict"]
            or sum(bool(r["paired_directory"]) for r in entries) != comp["pooled_discovery"]["strict_overlap"]
            or sum(int(r["strict_observations"]) for r in entries)
            != comp["all_budgets"]["totals"][arm]["strict"]
        ):
            raise ValueError(f"Structure counts disagree for {arm}")
    return rows


def check_archive(folder, rows):
    with ZipFile(folder / "daughters.zip") as z:
        verify_manifest(z)
        for name in ("comparison.json", "catalog.csv"):
            if z.read(name) != (folder / name).read_bytes():
                raise ValueError(f"Stale {name} in {folder}")
        for r in rows:
            key = r["directory"]
            replay = json.loads(z.read(f"{key}/replay.json"))
            relaxed = json.loads(z.read(f"{key}/relaxed.json"))
            verification = z.read(f"{key}/verification.json")
            if (
                digest(verification) != r["verification_sha256"]
                or relaxed["geometry_sha256"] != r["geometry_sha256"]
                or not relaxed["converged"]
                or not replay["full_grid"]
                or replay["decision"] != "qualified"
                or json.loads(verification)["decision"] != "qualified"
                or not z.read(f"{key}/structure.cif")
            ):
                raise ValueError(f"Invalid evidence at {key}")


def check_totals(folder, comp):
    """Reconcile the public totals and independently count sites and steps."""
    parents = read_table(folder, "parents")
    seeds = comp["seeds"]
    samples = comp.get("samples", 4)
    size = comp["cohort_size"]
    if samples not in (1, 4) or len(parents) != 2 * size * len(seeds):
        raise ValueError("Only include complete comparisons")
    attempts = read_table(folder, "attempts")
    groups = read_table(folder, "representatives")
    ids = {r["parent"] for r in parents}
    if len(ids) != size:
        raise ValueError("Incomplete parent cohort")
    matched = {}
    for arm in comp["methods"]:
        budgets = [r for r in parents if r["arm"] == arm]
        keys = {(r["parent"], int(r["seed"])) for r in budgets}
        if (
            len(keys) != len(budgets)
            or keys != {(pid, s) for pid in ids for s in seeds}
            or any(int(r["requested"]) != samples or int(r["proposed"]) != samples for r in budgets)
        ):
            raise ValueError("Incomplete or duplicate budgets")
        for seed in [*seeds, None]:
            part = [r for r in budgets if seed is None or int(r["seed"]) == seed]
            table = comp["all_budgets"] if seed is None else comp["per_seed"][str(seed)]
            totals = table["totals"][arm]
            for k, value in totals.items():
                if not math.isclose(sum(float(r[k]) for r in part), value, rel_tol=1e-12):
                    raise ValueError(f"Invalid {k} total at {folder}, {arm}, {seed}")
            if (
                totals["calls"] != totals["probes"] + totals["relax"] + totals["endpoint"]
                or totals["atom_calls"]
                != totals["probe_atoms"] + totals["relax_atoms"] + totals["endpoint_atoms"]
                or totals["calls"] < totals["nominal_calls"]
                or totals["atom_calls"] < totals["nominal_atom_calls"]
                or totals["nominal_relax"] != totals["steps"] + 3 * totals["proposed"]
                or totals["strict"] > totals["strict_draws"]
                or (samples == 1 and totals["strict"] != totals["strict_parents"])
            ):
                raise ValueError(f"Inconsistent costs or outcomes at {folder}")
        draws = [r for r in attempts if r["arm"] == arm]
        reps = [r for r in groups if r["arm"] == arm]
        if Counter((r["parent"], int(r["seed"]), int(r["draw"])) for r in draws) != {
            (pid, s, i): 1 for pid, s in keys for i in range(samples)
        }:
            raise ValueError("Incomplete draw records")
        reported = comp["all_budgets"]["totals"][arm]
        costs = Counter(
            proposed=len(draws),
            strict_draws=sum(r["strict"] == "True" for r in draws),
            representatives=len(reps),
            strict=sum(r["strict"] == "True" for r in reps),
            qualified=sum(r["decision"] == "qualified" for r in reps),
        )
        for row in draws:
            n, t, p = int(row["sites"]), int(row["steps"]), int(row["probes"])
            key = (row["parent"], row["seed"], row["draw"])
            source = (row["source_seed"], row["mode_ids"], n)
            if matched.setdefault(key, source) != source or int(row["probe_atoms"]) != n * p:
                raise ValueError(f"Mismatched draw or probe charges at {folder}, {key}")
            costs.update(
                steps=t,
                probes=p,
                probe_atoms=n * p,
                nominal_relax=t + 3,
                nominal_relax_atoms=n * (t + 3),
            )
        for row in reps:
            n = int(row["sites"])
            minima = [row[f"fc{k}_q{m}"] for k in (3, 4) for m in (16, 32)]
            strict = row["decision"] == "qualified" and all(x and float(x) >= 0 for x in minima)
            if (row["strict"] == "True") != strict:
                raise ValueError(f"Inconsistent strict decision at {folder}, arm {arm}")
            costs.update(nominal_endpoint=2 + 12 * n, nominal_endpoint_atoms=2 * n + 6 * n * n * (27 + 64))
        if any(reported[k] != v for k, v in costs.items()):
            raise ValueError(f"Nominal work or yield mismatch at {folder}, arm {arm}")


def row(comp, offgrid, seeds):
    all_seeds = seeds == comp["seeds"]
    if all_seeds:
        metrics, extra = comp["all_budgets"], offgrid["all_budgets"]
    else:
        key = str(seeds[0])
        metrics, extra = comp["per_seed"][key], offgrid["per_seed"][key]
    base, model = comp["methods"]
    change = metrics["paired"]["strict"]
    record = dict(
        cohort=comp["cohort"],
        draws_per_budget=comp.get("samples", 4),
        seeds=" ".join(map(str, seeds)),
        alternative=model,
        parents=comp["cohort_size"],
        budgets_per_arm=metrics["parent_budgets"],
        strict_overlap=metrics["strict_overlap"],
        change_per_budget=change["delta"],
        change_lo=change["interval"][0],
        change_hi=change["interval"][1],
    )
    for arm, suffix in ((base, "v1"), (model, "alternative")):
        totals = metrics["totals"][arm]
        for k in (
            "proposed",
            "strict",
            "strict_draws",
            "strict_parents",
            "qualified",
            "raw_deep",
            "nonconverged",
            "steps",
            "probes",
            "probe_atoms",
            "relax",
            "endpoint",
            *COSTS,
        ):
            record[f"{k}_{suffix}"] = totals[k]
        for k in ("retained", "below_floor"):
            record[f"offgrid_{k}_{suffix}"] = extra["totals"][arm][k]
        pooled = comp["pooled_discovery"]["totals"][arm] if all_seeds else totals
        record[f"deduplicated_strict_{suffix}"] = pooled["strict"]
        record[f"deduplicated_calls_per_strict_{suffix}"] = (
            pooled["calls"] / pooled["strict"] if pooled["strict"] else None
        )
    for k in COSTS:
        cost = metrics["per_strict"][k]
        name = k + "_per_strict"
        for arm, option in ((base, "baseline"), (model, "conditioned")):
            totals = metrics["totals"][arm]
            if not totals["strict"] and cost[option] is None:
                continue
            if not totals["strict"] or not math.isclose(
                totals[k] / totals["strict"], cost[option], rel_tol=1e-12
            ):
                raise ValueError(f"Inconsistent {k} per minimum")
        record[f"{name}_v1"] = cost["baseline"]
        record[f"{name}_alternative"] = cost["conditioned"]
        record[f"{name}_ratio"] = cost["ratio"]
        record[f"{name}_ratio_lo"], record[f"{name}_ratio_hi"] = cost["ratio_ci"]["interval"] or (None, None)
    return record


def summarize(*, check=False, full=False, refit=False):
    weights = check_model(refit=refit)
    rows = {}
    for path in sorted(REPORTS.glob("*/comparison.json")):
        comp = json.loads(path.read_bytes())
        folder = path.parent
        offgrid = json.loads((folder / "offgrid.json").read_bytes())
        if comp["checkpoints"] != {arm: weights[arm] for arm in comp["methods"]}:
            raise ValueError(f"Unexpected checkpoint at {folder}")
        if comp["prefix"] is not None or comp["evaluated_parents"] != comp["cohort_size"]:
            raise ValueError(f"Incomplete comparison at {folder}")
        raw = full or (folder / "daughters.zip").exists()
        check_totals(folder, comp)
        entries = check_catalog(folder, comp)
        if raw:
            check_archive(folder, entries)
        subsets = [[k] for k in comp["seeds"]]
        if len(subsets) > 1:
            subsets.append(comp["seeds"])
        for seeds in subsets:
            values = row(comp, offgrid, seeds)
            key = (values["cohort"], values["draws_per_budget"], values["alternative"], tuple(seeds))
            if values != rows.setdefault(key, values):
                raise ValueError(f"Overlapping reports disagree for {key}")
        print(
            folder.name,
            len(comp["seeds"]),
            "seed(s) checked",
            "with archives" if raw else "from published tables",
        )
    if not rows:
        raise ValueError("No physical reports to check")
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=next(iter(rows.values())).keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[k] for k in sorted(rows, key=lambda k: (k[0], -k[1], k[2], len(k[3]), k[3])))
    path = REPORTS / "overview.csv"
    if check:
        if path.read_text() != output.getvalue():
            raise ValueError("Outdated comparison table")
    else:
        path.write_text(output.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check the existing comparison table without writing"
    )
    parser.add_argument("--full", action="store_true", help="Require local structure archives")
    parser.add_argument(
        "--refit", action="store_true", help="Check local fit and audit hashes in place of the released hash"
    )
    args = parser.parse_args()
    summarize(check=args.check, full=args.full, refit=args.refit)
