"""Paired comparison on frozen LowK starts and variable-cell trajectories."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
import fcntl
import time
from pathlib import Path

from pusher import deduplication, disjoint, reduction, variable
from pusher.artifacts import bind, load, save, sha
from pusher.evaluation import group_candidates, measure
from pusher.physics import POLICY, atoms, geometry_sha256, properties, qualify
from pusher.replay import replay
from pusher.runtime import Config, Session
from pusher.structures import parent_equivalent
from pusher_model.release_geometry import _Geometries

LEDGER = "a5c6a143d4af969d25544caf6b6d814db01478f1913b3336f01d404f0ab6d51a"


def cases(archive):
    ledger = archive / "inputs/test/s29/ledger.json"
    if sha(ledger) != LEDGER:
        raise ValueError("Wrong proposal ledger")
    for c in load(ledger)["cases"][:115]:
        path = archive / c["file"]
        plan = load(archive / "runs/test/s29/plans" / c["pid"] / "LowK.json")
        if sha(path) != c["sha256"] or plan["inputs"] != c["sha256"]:
            raise ValueError("Archived starts changed")
        yield c["pid"], plan, load(path)["draws"]["LowK"]


def inputs(archive, row, draw):
    source = archive / row["path"]
    ref = archive / "evidence/test/references" / row["parent"] / "reference.json"
    rec = load(source / "relaxed.json")
    reference = load(ref)
    if not (
        sha(ref) == row["reference_sha"]
        and sha(source / "relaxed.json") == row["relaxed_sha"]
        and sha(source / "trajectory.npz") == rec["trajectory_sha256"]
        and rec["geometry_sha256"] == row["tag"] == geometry_sha256(rec["geometry"])
        and reference["parent"] == draw["parent"]
        and row["parent"] == draw["parent_sha"] == geometry_sha256(draw["parent"])
        and row["start"] == draw["start_sha"] == geometry_sha256(draw["geometry"])
        and draw["geometry"] == load(source / "start.json")["geometry"]
        and draw["draw"] == row["draw"]
        and rec["protocol"] == variable.CELL_ID
    ):
        raise ValueError(f"Changed endpoint or draw at {source}")
    return source, rec, reference


def prepare(archive, out):
    calc = Session(Config(device="cuda:0")).calc
    plans = {}
    # Warm up the calculator outside the single-point timing.
    _, _, draws = next(cases(archive))
    properties(atoms(draws[0]["geometry"], calc))
    for pid, plan, draws in cases(archive):
        rows = []
        for row, draw in zip(plan["rows"], draws, strict=True):
            source, rec, ref = inputs(archive, row, draw)
            d = out / pid / str(row["draw"])
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "relaxed.json").exists():
                (d / "relaxed.json").write_bytes((source / "relaxed.json").read_bytes())
            if sha(d / "relaxed.json") != row["relaxed_sha"]:
                raise ValueError("Changed relaxation")
            status = "nonconverged"
            if rec["converged"]:
                if not variable.passed(rec):
                    raise ValueError("Unconverged candidate")
                status = (
                    "parent_equivalent"
                    if parent_equivalent(ref["parent"], rec["geometry"])
                    else ("candidate" if rec["energy_ev"] < ref["energy_ev"] else "not_lower")
                )
            if status != row["status"]:
                raise ValueError((pid, row["draw"], status, row["status"]))
            a = dict(
                draw=row["draw"],
                sites=row["n"],
                steps=row["steps"],
                status=status,
                geometry_sha256=row["tag"],
                fmax=row["fmax"],
                path=row["path"],
                start=row["start"],
            )
            if status == "candidate":
                t = time.perf_counter()
                selected, info = reduction.select(d, rec, ref, calc)
                if not (d / "reduction-time.json").exists():
                    save(d / "reduction-time.json", time.perf_counter() - t)
                a.update(info, geometry_sha256=selected["geometry_sha256"], fmax=selected["fmax_ev_a"])
            rows.append(a)
        matches = _Geometries(match_supercells=False)
        start = time.perf_counter()
        for a in rows:
            if a["status"] == "candidate":
                rec = reduction.verification_record(out / pid / str(a["draw"]))
                matches.add(rec["geometry"], a["geometry_sha256"])
        groups = group_candidates(rows, matches)
        plans[pid] = dict(rows=rows, groups=groups, seconds=time.perf_counter() - start)
        print(pid, len(groups), flush=True)
    save(out / "current.json", plans)
    queue(out, archive, plans)


def queue(out, archive, plans):
    todo = []
    for pid, p in plans.items():
        for a in p["rows"]:
            if a["status"] != "candidate":
                continue
            if not (archive / a["path"] / "verified.json").exists() or a["sites"] != a["verification_sites"]:
                todo.append((a["sites"] * a["verification_sites"], pid, a["draw"]))
    print(
        "groups",
        sum(len(p["groups"]) for p in plans.values()),
        "new",
        len(todo),
        "work",
        sum(j[0] * 546 for j in todo),
        flush=True,
    )
    save(out / "queue.json", sorted(todo, reverse=True))


def work(out, stage):
    calc = Session(Config(device="cuda:0")).calc if stage == "force" else None
    for _, pid, i in load(out / "queue.json"):
        d = out / pid / str(i)
        receipt = d / (stage + "-time.json")
        with (d / (stage + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if receipt.exists() or (stage == "verify" and not (d / "force-time.json").exists()):
                continue
            rec = reduction.verification_record(d)
            print(stage, pid, i, "start", flush=True)
            start = time.perf_counter()
            if stage == "force":
                disjoint.forces(d, rec, calc)
            else:
                bind(d / "verification.json", qualify(rec, None, d, "target", adaptive=False))
                bind(d / "replay.json", replay(d, quarantine=True))
            save(receipt, time.perf_counter() - start)
            print(stage, pid, i, load(receipt), flush=True)


def selections(archive, out):
    """Freeze all three membership lists before reading any phonon classifications."""
    current = load(out / "current.json")
    result = {}
    for pid, plan, draws in cases(archive):
        rows = current[pid]["rows"]
        actual, selected, original = {}, {}, []
        for a, r, draw in zip(rows, plan["rows"], draws, strict=True):
            i = a["draw"]
            d = out / pid / str(i)
            _, rec, ref = inputs(archive, r, draw)
            if (a["start"], a["status"], a["sites"], a["steps"]) != (
                r["start"],
                r["status"],
                r["n"],
                r["steps"],
            ):
                raise ValueError("Mismatched launch")
            original.append(
                dict(
                    draw=i,
                    geometry_sha256=r["tag"],
                    fmax=r["fmax"],
                    sites=r["n"],
                    steps=r["steps"],
                    status=r["status"],
                )
            )
            if a["status"] == "candidate":
                actual[i] = rec
                choice, meta = reduction.select(d, rec, ref, None, checking=True)
                if (
                    any(a[k] != v for k, v in meta.items())
                    or a["geometry_sha256"] != choice["geometry_sha256"]
                ):
                    raise ValueError("Reduction disagreement")
                selected[i] = choice
                a["stress_gpa"] = choice["stress_gpa"]

        policies = {}
        for key, attempts, records in [("original", original, actual), ("reduction", rows, selected)]:
            start = time.perf_counter()
            matches = _Geometries(match_supercells=key == "original")
            for record in records.values():
                matches.add(record["geometry"], record["geometry_sha256"])
            groups = group_candidates(attempts, matches, smallest_first=key != "original")
            seconds = time.perf_counter() - start
            expected = plan["groups"] if key == "original" else current[pid]["groups"]
            if [(g["rep"], g["members"]) for g in groups] != [(g["rep"], g["members"]) for g in expected]:
                raise ValueError(f"Grouping changed {pid} {key}")
            policies[key] = dict(groups=groups, seconds=seconds)
        start = time.perf_counter()
        groups, proof = deduplication.group(rows, selected)
        policies["physical"] = dict(groups=groups, seconds=time.perf_counter() - start)
        result[pid] = dict(policies=policies, attempts=rows, proof=proof)
    save(out / "selections.json", dict(ledger=LEDGER, protocol=deduplication.PROTOCOL, parents=result))
    print(
        "Frozen groups",
        {key: sum(len(p["policies"][key]["groups"]) for p in result.values()) for key in policies},
    )


POLICIES = ("original", "reduction", "physical")


def recheck(task):
    d, target = task
    receipt = target / "audit.json"
    if receipt.exists() and ("verification_sha256" in load(receipt) or not (d / "verified.json").exists()):
        return
    start = time.perf_counter()
    rec = load(d / "relaxed.json")
    variable.check_trajectory(load(d / "start.json")["geometry"], rec, d / "trajectory.npz")
    proof = dict(relaxed_sha256=sha(d / "relaxed.json"), trajectory_seconds=time.perf_counter() - start)
    if (d / "verified.json").exists():
        start = time.perf_counter()
        check = replay(d, quarantine=True)
        stored = load(d / "replay.json")
        if check and "max_delta_thz" in check:
            proof["error_thz"] = check["max_delta_thz"]
            check["max_delta_thz"] = stored["max_delta_thz"]
        # Worker 10 included the exception text as well as the structured
        # quarantine reason. Require exact diagnostics and decisions below.
        if (
            check
            and check.get("reason") == "ambiguous_direct_gamma"
            and stored.get("error") == "Could not identify three rigid translations in direct replay"
        ):
            proof["archive_error"] = stored.pop("error")
        if check != stored:
            raise ValueError(f"Replay disagreement in {d}")
        proof.update(
            verification_sha256=sha(d / "verification.json"), replay_seconds=time.perf_counter() - start
        )
    save(receipt, proof)


def audit(archive, out, workers):
    tasks = []
    for pid, plan, draws in cases(archive):
        for row, draw in zip(plan["rows"], draws, strict=True):
            source, _, _ = inputs(archive, row, draw)
            tasks.append((source, out / pid / str(row["draw"])))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(recheck, tasks))


def attempts(p, policy):
    if policy != "original":
        return p["attempts"]
    return [dict(sites=a["sites"], steps=a["steps"]) for a in p["attempts"]]


def workload(p, policy):
    rows = attempts(p, policy)
    groups = [dict(g, force_cells=POLICY["force_cells"]) for g in p["policies"][policy]["groups"]]
    counts = variable.nominal_work(rows, groups)
    costs = [variable.phonon_work(rows[g["rep"]], g["force_cells"]) for g in groups]
    return dict(
        groups=len(groups),
        phonon_calls=sum(c for c, n in costs),
        phonon_atoms=sum(n for c, n in costs),
        **counts,
    )


def timing_panel(plans):
    """Choose by workload alone, without looking at qualification."""
    scores = []
    for pid, p in plans.items():
        counts = [workload(p, key) for key in POLICIES]
        if counts[1]["groups"] != counts[2]["groups"]:
            scores.append((sum(c["nominal_atom_evaluations"] for c in counts), pid))
    return [pid for score, pid in sorted(scores)[:4]]


def timed(archive, out, shard, shards):
    """Fresh verification wall clock from identical post-relaxation inputs, no force reuse."""
    import torch

    calc = Session(Config(device="cuda:0")).calc
    plans = load(out / "selections.json")["parents"]
    panel = timing_panel(plans)
    data = {pid: (p, draws) for pid, p, draws in cases(archive) if pid in panel}
    properties(atoms(data[panel[0]][1][0]["geometry"], calc))
    _Geometries()
    for j, pid in enumerate(panel):
        if j % shards != shard:
            continue
        plan, draws = data[pid]
        offset = j % len(POLICIES)
        for key in POLICIES[offset:] + POLICIES[:offset]:
            folder = out / "timed" / pid / key
            if (folder / "elapsed.json").exists():
                continue
            folder.mkdir(parents=True, exist_ok=False)
            for row, draw in zip(plan["rows"], draws, strict=True):
                d, _, ref = inputs(archive, row, draw)
                loc = folder / str(row["draw"])
                loc.mkdir()
                for name in ("relaxed.json", "trajectory.npz", "start.json"):
                    shutil.copyfile(d / name, loc / name)
                save(loc / "reference.json", ref)
            torch.cuda.synchronize()
            start = time.perf_counter()
            summary = measure(
                folder,
                draws,
                calc,
                cell="variable",
                lowk=True,
                adaptive=False,
                reduce_cells=key != "original",
                physical_matching=key == "physical",
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            expected = plans[pid]["policies"][key]["groups"]
            actual = [{k: g[k] for k in ("rep", "members", "geometry_sha256")} for g in summary["groups"]]
            if actual != expected:
                raise ValueError(f"Fresh grouping changed for {pid} {key}")
            save(folder / "elapsed.json", elapsed)
            print(pid, key, elapsed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "select", "audit", "force", "verify", "timed", "report"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    archive, out = args.archive, args.out
    if args.stage in ("force", "verify"):
        work(out, args.stage)
    elif args.stage == "select":
        selections(archive, out)
    elif args.stage == "prepare":
        prepare(archive, out)
    elif args.stage == "audit":
        audit(archive, out, args.workers)
    elif args.stage == "timed":
        timed(archive, out, args.shard, args.workers)
    elif args.stage == "report":
        from experiments.cell_report import report

        report(archive, out)


if __name__ == "__main__":
    main()
