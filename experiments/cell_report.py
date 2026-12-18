"""Compare frozen selections with separately checked candidate labels and stage times."""

import csv
import json
import math
from collections import Counter
from itertools import combinations

from pusher import deduplication, mesh, reduction, variable
from pusher.artifacts import load, save, sha
from pusher.physics import POLICY, force_identity, geometry_sha256

from .cell_benchmark import LEDGER, POLICIES, cases, timing_panel, workload


def check(condition, context):
    if not condition:
        raise ValueError(f"Inconsistent benchmark evidence at {context}")


def elapsed(path, stage=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return sum(r["seconds"] for r in rows if stage is None or r["stage"] == stage)


def outcome(path, rec, sites, *, archived):
    """Bind force and replay evidence to this exact cell, including the expansion."""
    receipt = load(path / "verification.json")
    replay = load(path / "replay.json")
    tag = geometry_sha256(rec["geometry"])
    check(rec["geometry_sha256"] == tag, path)
    force_cells = []
    for k in POLICY["force_cells"]:
        d = path / f"fc{k}"
        check(load(d / "identity.json") == force_identity(rec, k), d)
        check(load(d / "started.json")["force_supercell_sites"] == sites * k**3, d)
        check(load(d / "cost.json")["force_calls"] == 1 + 6 * len(rec["geometry"]["species"]), d)
        force_cells.append(dict(k=k, ifc_sha256=sha(d / "raw.npz"), baseline_sha256=sha(d / "baseline.npz")))
    decision, reason = receipt["decision"], receipt["reason"]
    cells = receipt["cells"]
    if cells:
        check((decision, reason) == mesh.decide(cells, "target", POLICY), path)
        for c, force in zip(cells, force_cells, strict=True):
            check(
                c["force_cell"] == force["k"]
                and all(c[k] == force[k] for k in ("ifc_sha256", "baseline_sha256")),
                path,
            )
        if replay.get("reason") == "ambiguous_direct_gamma":
            decision, reason = replay["decision"], replay["reason"]
        else:
            check(replay["decision"] == decision and 0 <= replay["max_delta_thz"] < 2e-5, path)
    else:
        check(reason == "gamma_translations" and decision == "inconclusive" and replay is None, path)
    minima = [level["minimum_frequency_thz"] for c in cells for level in (c["half_mesh"], c)]
    strict = decision == "qualified" and len(minima) == 4 and min(minima) >= 0
    label = "strict" if strict else ("tolerance_only" if decision == "qualified" else decision)
    if archived:
        v = load(path / "verified.json")
        check(
            load(path / "forces.json")
            == dict(tag=tag, relaxed_sha256=sha(path / "relaxed.json"), cells=force_cells),
            path,
        )
        for name in ("forces", "replay", "verification"):
            check(v[name + "_sha256"] == sha(path / (name + ".json")), path)
        check(
            (v["tag"], v["decision"], v["reason"], v["strict"], v["minima_thz"])
            == (tag, decision, reason, strict, minima),
            path,
        )
        force = elapsed(path / "force_times.jsonl")
        post = elapsed(path / "post_times.jsonl", "verify")
    else:
        force, post = (load(path / f"{key}-time.json") for key in ("force", "verify"))
    check(force > 0 and post > 0, path)
    return dict(
        label=label,
        strict=strict,
        reason=reason,
        decision=decision,
        minima_thz=minima,
        archived=archived,
        force_seconds=force,
        verify_seconds=post,
        verification_sha256=sha(path / "verification.json"),
        geometry_sha256=tag,
        replay_error_thz=(replay or {}).get("max_delta_thz"),
    )


def evidence(archive, out, pid, p, plan):
    archived, selected, records = {}, {}, {}
    for a, r in zip(p["attempts"], plan["rows"], strict=True):
        i = a["draw"]
        d = out / pid / str(i)
        audit = load(d / "audit.json")
        check(
            r["start"] == a["start"]
            and audit["relaxed_sha256"] == r["relaxed_sha"] == sha(d / "relaxed.json"),
            d,
        )
        if a["status"] != "candidate":
            continue
        check(sha(d / "reduction.json") == a["reduction_sha256"], d)
        src = archive / a["path"]
        rec = records[i] = reduction.verification_record(d)
        if (src / "verified.json").exists():
            check(audit["verification_sha256"] == sha(src / "verification.json"), src)
            archived[i] = outcome(src, load(d / "relaxed.json"), a["sites"], archived=True)
        if (
            i in archived
            and archived[i]["geometry_sha256"] == a["geometry_sha256"]
            and "expansion_matrix" not in rec
        ):
            selected[i] = archived[i]
        else:
            selected[i] = outcome(d, rec, a["sites"], archived=False)
        check(selected[i]["geometry_sha256"] == a["geometry_sha256"], d)
    groups, proof = deduplication.group(p["attempts"], records)
    check(groups == p["policies"]["physical"]["groups"] and proof == p["proof"], pid)
    return archived, selected


def membership(groups):
    assignment = {}
    for group in groups:
        check(group["rep"] in group["members"], group)
        for i in group["members"]:
            check(i not in assignment, group)
            assignment[i] = group["rep"]
    return assignment


def disagreement(left, right):
    """Direction is reference to prediction. Labels are mutually exclusive."""
    return dict(
        compared=1,
        classification=int(left["label"] != right["label"]),
        decision=int(left["decision"] != right["decision"]),
        strict=int(left["strict"] != right["strict"]),
        lost_strict=int(left["strict"] and not right["strict"]),
        gained_strict=int(right["strict"] and not left["strict"]),
    )


def compare(pid, p, raw, selected, archive_row, out):
    assignments = {key: membership(p["policies"][key]["groups"]) for key in POLICIES}
    ids = assignments["physical"]
    stable = {ids[i] for outcomes in (raw, selected) for i, v in outcomes.items() if v["strict"]}
    rows = p["attempts"]
    reduction_seconds = sum(load(out / pid / str(i) / "reduction-time.json") for i in selected)
    costs, draws, errors = {}, [], {}
    labels = {"audit": selected}
    for key in POLICIES:
        policy = p["policies"][key]
        reps = raw if key == "original" else selected
        check(set(assignments[key]) == set(selected), pid)
        checked = {}
        for g in policy["groups"]:
            i = g["rep"]
            check(g["geometry_sha256"] == reps[i]["geometry_sha256"], pid)
            checked[i] = reps[i]
        labels[key] = {i: checked[rep] for i, rep in assignments[key].items()}
        credited = {ids[i] for i, v in checked.items() if v["strict"]}
        wall = dict(
            relax_seconds=float(archive_row["relax_seconds"]),
            reduction_seconds=0 if key == "original" else reduction_seconds,
            grouping_seconds=policy["seconds"],
            force_seconds=sum(v["force_seconds"] for v in checked.values()),
            verify_seconds=sum(v["verify_seconds"] for v in checked.values()),
        )
        wall["serial_seconds"] = sum(wall.values())
        costs[key] = dict(
            **workload(p, key),
            **wall,
            strict_groups=sum(v["strict"] for v in checked.values()),
            qualified=sum(v["decision"] == "qualified" for v in checked.values()),
            distinct_strict=len(credited),
            covered=int(bool(credited)),
            missed=len(stable - credited),
            cross_size_groups=sum(
                len({rows[i]["sites"] for i in g["members"]}) > 1 for g in policy["groups"]
            ),
            fresh_groups=sum(not v["archived"] for v in checked.values()),
        )
        costs[key]["missing_ids"] = sorted(stable - credited)
    for field, col in [
        ("groups", "groups"),
        ("strict_groups", "strict"),
        ("nominal_calls", "calls"),
        ("nominal_atom_evaluations", "atoms"),
        ("phonon_atoms", "phonon_atoms"),
        ("phonon_calls", "phonon_calls"),
        ("force_seconds", "phonon_seconds"),
        ("verify_seconds", "verify_cpu_elapsed"),
    ]:
        check(math.isclose(costs["original"][field], float(archive_row[col]), rel_tol=1e-10), (pid, field))
    for key in POLICIES:
        missing = set(costs[key]["missing_ids"])
        for other in POLICIES:
            costs[key]["missed_vs_" + other] = len(missing - set(costs[other]["missing_ids"]))
    # Also score against the two older partitions. Count only verified strict
    # representatives, never all the members inheriting a representative's label.
    for reference in ("original", "reduction"):
        partition = assignments[reference]
        strict = {i for i in set(partition.values()) if labels[reference][i]["strict"]}
        for key in POLICIES:
            covered = {partition[i] for i in set(assignments[key].values()) if labels[key][i]["strict"]}
            costs[key][reference + "_groups_without_strict_rep"] = len(strict - covered)
            costs[key]["distinct_in_" + reference] = len(covered)

    def add(key, left, right):
        errors.setdefault(key, Counter()).update(disagreement(left, right))

    for i, observed in selected.items():
        row = dict(
            pid=pid,
            draw=i,
            sites=rows[i]["sites"],
            verified_sites=rows[i]["verification_sites"],
            reason=rows[i]["reduction_reason"],
            audit_label=observed["label"],
            audit_min_thz=min(observed["minima_thz"], default=None),
            raw_label=raw[i]["label"] if i in raw else None,
        )
        for key in POLICIES:
            rep = assignments[key][i]
            row[key + "_rep"] = rep
            row[key + "_label"] = labels[key][i]["label"]
            if key == "physical" and i != rep:
                size = "cross_size" if rows[i]["sites"] != rows[rep]["sites"] else "same_size"
                add("physical_merged_" + size, observed, labels[key][i])
                if rows[i]["verification_sites"] != rows[rep]["verification_sites"]:
                    add("physical_different_verification_sizes", observed, labels[key][i])
            if key == "original" and i == rep and rows[i]["sites"] != rows[i]["verification_sites"]:
                add("direct_before_after_reduction", raw[i], observed)
        for a, b in combinations(labels, 2):
            add(a + "_to_" + b, labels[a][i], labels[b][i])
        draws.append(row)
    return costs, draws, errors


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    total = Counter()
    for r in rows:
        total.update({k: v for k, v in r.items() if type(v) in (int, float)})
    for k in ("distinct_strict", "strict_groups"):
        total["seconds_per_" + k] = total["serial_seconds"] / total[k] if total[k] else None
    if "relax_seconds" in total:
        total["post_relax_seconds_per_distinct"] = (
            (total["serial_seconds"] - total["relax_seconds"]) / total["distinct_strict"]
            if total["distinct_strict"]
            else None
        )
    return dict(total)


def direct_panel(out, plans, draws):
    panel = timing_panel(plans)
    lookup = {(r["pid"], r["draw"]): r for r in draws}
    rows = []
    for pid in panel:
        for key in POLICIES:
            d = out / "timed" / pid / key
            result = load(d / "summary.json")
            check(
                [{k: g[k] for k in ("rep", "members", "geometry_sha256")} for g in result["groups"]]
                == plans[pid]["policies"][key]["groups"],
                d,
            )
            ids = membership(plans[pid]["policies"]["physical"]["groups"])
            strict = {ids[g["rep"]] for g in result["groups"] if g["strict"]}
            changes = 0
            for g in result["groups"]:
                label = (
                    "strict"
                    if g["strict"]
                    else ("tolerance_only" if g["decision"] == "qualified" else g["decision"])
                )
                changes += label != lookup[pid, g["rep"]][key + "_label"]
            rows.append(
                dict(
                    pid=pid,
                    policy=key,
                    serial_seconds=load(d / "elapsed.json"),
                    groups=len(result["groups"]),
                    strict_groups=sum(g["strict"] for g in result["groups"]),
                    distinct_strict=len(strict),
                    changed_class=changes,
                )
            )
    table(out / "timed.csv", rows)
    return {key: summarize(r for r in rows if r["policy"] == key) for key in POLICIES}


def retry_cost(plans, checks):
    """Post hoc sensitivity only. No retry feeds the production matcher or main benchmark."""
    total = Counter()
    for pid, p in plans.items():
        labels = checks[pid]["selected"]
        rows = p["attempts"]
        for group in p["policies"]["physical"]["groups"]:
            rep = group["rep"]
            if labels[rep]["decision"] != "inconclusive":
                continue
            # Members are already ordered by workload, force, stress and draw.
            larger = [i for i in group["members"] if rows[i]["sites"] > rows[rep]["sites"]]
            if larger:
                i = larger[0]
                calls, atoms = variable.phonon_work(rows[i], POLICY["force_cells"])
                total.update(
                    groups=1,
                    recovered=int(labels[i]["strict"]),
                    phonon_calls=calls,
                    phonon_atoms=atoms,
                    seconds=labels[i]["force_seconds"] + labels[i]["verify_seconds"],
                )
    return dict(total)


def report(archive, out):
    frozen = load(out / "selections.json")
    check(frozen["ledger"] == LEDGER and frozen["protocol"] == deduplication.PROTOCOL, out)
    with (archive / "reports/s29/prefix_main-grid/parents.csv").open() as f:
        archived = {r["pid"]: r for r in csv.DictReader(f) if r["arm"] == "LowK"}
    parents, draws, errors, checks = [], [], {}, {}
    for pid, plan, _ in cases(archive):
        p = frozen["parents"][pid]
        raw, selected = evidence(archive, out, pid, p, plan)
        checks[pid] = dict(raw=raw, selected=selected)
        costs, rows, diffs = compare(pid, p, raw, selected, archived[pid], out)
        for key, c in costs.items():
            parents.append(dict(pid=pid, policy=key, **c))
        draws.extend(rows)
        for key, v in diffs.items():
            errors.setdefault(key, Counter()).update(v)
    totals = {k: summarize(r for r in parents if r["policy"] == k) for k in POLICIES}
    catalog = {s["distinct_strict"] + s["missed"] for s in totals.values()}
    check(len(catalog) == 1, out)
    save(out / "evidence.json", checks)
    table(out / "parents.csv", parents)
    table(out / "candidates.csv", draws)
    all_checks = [v for p in checks.values() for d in p.values() for v in d.values()]
    result = dict(
        ledger=LEDGER,
        selections_sha256=sha(out / "selections.json"),
        protocol=deduplication.PROTOCOL,
        parents=len(checks),
        candidates=len(draws),
        stable_catalog=catalog.pop(),
        policies=totals,
        disagreements=errors,
        reductions=Counter(r["reason"] for r in draws),
        max_replay_error_thz=max(v["replay_error_thz"] or 0 for v in all_checks),
        unique_receipts=len({v["verification_sha256"] for v in all_checks}),
        from_archive=sum(len(p["raw"]) for p in checks.values()),
        fresh=sum(not v["archived"] for p in checks.values() for v in p["selected"].values()),
        exploratory_retry=retry_cost(frozen["parents"], checks),
    )
    if all(
        (out / "timed" / pid / key / "elapsed.json").exists()
        for pid in timing_panel(frozen["parents"])
        for key in POLICIES
    ):
        result["direct_panel"] = direct_panel(out, frozen["parents"], draws)
    save(out / "summary.json", result)
    print(json.dumps(result, indent=2))
