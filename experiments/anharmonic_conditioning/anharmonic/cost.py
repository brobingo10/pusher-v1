"""Trace actual force work and independently check the v1 nominal accounting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from pusher.artifacts import load, sha
from pusher.physics import POLICY, PROTOCOL

from .velocity import MIXED


def probe_cost(plan, draws):
    """A probe is one geometry, independent of batch size."""
    conditioning = plan.get("conditioning", {})
    variant = conditioning.get("variant", "masked")
    measured = variant != "masked" and conditioning["control"] == "measured"
    seen = set()
    charged = Counter(probes=0, probe_atoms=0, networks=0, encodings=0)
    for draw in draws:
        key = tuple(draw["selection"]["mode_ids"])
        fresh = key not in seen
        seen.add(key)
        sites = len(draw["parent"]["species"])
        if variant == "quartic":
            # The optional amplitude comparator depends on the draw-specific
            # v1 solution, so an encoding cache hit still costs a signed pair.
            calls = 2
        else:
            calls = (2 if variant in MIXED else 2 * len(key)) if measured and fresh else 0
        if (
            draw.get("force_probe_evaluations", 0) != calls
            or draw.get("force_probe_atoms", 0) != calls * sites
            or draw["parent_encoder_evaluations"] != int(fresh)
        ):
            raise ValueError("Probe cost inconsistent with model or cache")
        charged.update(
            probes=calls,
            probe_atoms=calls * sites,
            networks=draw["network_evaluations"],
            encodings=int(fresh),
        )
    return charged


def nominal_work(attempts, groups):
    """Generation-cell baselines and signed forces in actual supercells."""
    counts = Counter(relax=0, relax_atoms=0, endpoint=0, endpoint_atoms=0)
    for draw in attempts:
        n, steps = draw["sites"], draw["steps"]
        # Same-cell reference, initial, BFGS updates, and rebuilt endpoint.
        counts.update(relax=steps + 3, relax_atoms=(steps + 3) * n)
    for group in groups:
        n = attempts[group["rep"]]["sites"]
        for scale in POLICY["force_cells"]:
            counts.update(endpoint=1 + 6 * n, endpoint_atoms=n + 6 * n * n * scale**3)
    return counts


def interruption(folder):
    """Reconcile a terminated process with the two independent work meters.

    The trace contains returned calculator calls. The stock force-cell meter
    also charges immediately before a call, even if it never returns. Only a
    saved, hash-bound prefix can account for such a missing return. Estimate
    the missing phase time through the last flush, excluding downtime.
    """
    path = folder / "interruption.json"
    if not path.exists():
        return 0.0, 0.0, None
    event = load(path)
    with (folder / "calls.jsonl").open("rb") as f:
        prefix = f.read(event["trace_bytes"])
    calls = [json.loads(line) for line in prefix.splitlines()]
    stage, draw = event["stage"], event["draw"]
    relax = stage == "relax"
    start = event["inputs_mtime_ns" if relax else "stage_start_mtime_ns"]
    elapsed = (event["last_call_mtime_ns"] - start) * 1.0e-9
    seconds = sum(c["seconds"] for c in calls if (c["stage"] == "relax") == relax)
    if (
        stage not in ("relax", "fc3", "fc4")
        or hashlib.sha256(prefix).hexdigest() != event["trace_sha256"]
        or len(calls) != event["trace_records"]
        or not calls
        or (calls[-1]["stage"], calls[-1]["draw"]) != (stage, draw)
        or sum(c["draw"] == draw and c["stage"] == stage for c in calls) != event["calls_on_draw"]
        or not 0 < seconds <= elapsed
    ):
        raise ValueError("Interrupted phase timing does not match the original force trace")
    if relax:
        return elapsed, 0.0, None
    if (
        event["calls_charged"] != event["calls_on_draw"] + 1
        or event["signed_forces_saved"] != event["calls_on_draw"] - 1
        or event["sites"] != calls[-1]["sites"]
    ):
        raise ValueError("Interrupted endpoint needs independent evidence of an unreturned force call")
    return 0.0, elapsed, event


def cost_record(folder: Path, plan, draws, report):
    if report["protocol"] != PROTOCOL or report["receipt_sha256"] != sha(folder / "receipt.json"):
        raise ValueError("Evidence belongs to another run")
    work = probe_cost(plan, draws)
    attempts, groups = report["attempts"], report["groups"]
    nominal = nominal_work(attempts, groups)
    calls = folder / "calls.jsonl"
    trace = [json.loads(line) for line in calls.read_bytes().splitlines()] if calls.exists() else []
    actual = Counter(
        relax=0,
        relax_atoms=0,
        endpoint=0,
        endpoint_atoms=0,
        failed_calls=0,
        failed_atoms=0,
        force_seconds=0.0,
    )
    by_stage = Counter()
    for c in trace:
        if c["stage"] not in ("relax", "fc3", "fc4"):
            raise ValueError("Unexpected calculation in physical work meter")
        prefix = "relax" if c["stage"] == "relax" else "endpoint"
        n = attempts[c["draw"]]["sites"]
        if c["sites"] not in ({n} if prefix == "relax" else {n, n * int(c["stage"][-1]) ** 3}):
            raise ValueError("Metered atom count mismatch")
        actual[prefix] += 1
        actual[prefix + "_atoms"] += c["sites"]
        actual["force_seconds"] += c["seconds"]
        by_stage[c["draw"], c["stage"]] += 1
        if not c["success"]:
            actual.update(failed_calls=1, failed_atoms=c["sites"])
    for a in attempts:
        if by_stage[a["draw"], "relax"] < a["steps"] + 3:
            raise ValueError("Short relaxation trace")
    old_relax, old_fc, pending = interruption(folder)
    for g in groups:
        for size in POLICY["force_cells"]:
            fc = f"fc{size}"
            loc = folder / "evaluation" / str(g["rep"]) / fc
            charged = load(loc / "cost.json")["force_calls"]
            if pending and (g["rep"], fc) == (pending["draw"], pending["stage"]):
                sites = attempts[g["rep"]]["sites"] * size**3
                if sites != pending["sites"] or charged != by_stage[g["rep"], fc] + 1:
                    raise ValueError("The stock meter did not confirm the interrupted signed evaluation")
                actual.update(endpoint=1, endpoint_atoms=sites, failed_calls=1, failed_atoms=sites)
                by_stage[g["rep"], fc] += 1
                pending = None
            if by_stage[g["rep"], fc] != charged or charged < 6 * attempts[g["rep"]]["sites"] + 1:
                raise ValueError(f"Incomplete or inconsistent force trace at {loc}")
    if pending is not None or any(actual[k] < v for k, v in nominal.items()):
        raise ValueError("Missing force or atom evaluations")
    work.update(actual)
    work.update({f"nominal_{key}": value for key, value in nominal.items()})
    work["calls"] = work["probes"] + work["relax"] + work["endpoint"]
    work["atom_calls"] = work["probe_atoms"] + work["relax_atoms"] + work["endpoint_atoms"]
    work["nominal_calls"] = work["probes"] + nominal["relax"] + nominal["endpoint"]
    work["nominal_atom_calls"] = work["probe_atoms"] + nominal["relax_atoms"] + nominal["endpoint_atoms"]
    work["precheck_calls"] = work["probes"] + work["relax"]
    work["precheck_atoms"] = work["probe_atoms"] + work["relax_atoms"]
    gpu, cpu = load(folder / "gpu.json"), load(folder / "cpu.json")
    if cpu["report_sha256"] != sha(folder / "report.json"):
        raise ValueError("Changed physical report")
    work.update(
        proposal_seconds=load(folder / "proposal-time.json")["seconds"],
        relax_seconds=gpu["relax_seconds"] + old_relax,
        fc_seconds=gpu["fc_seconds"] + old_fc,
        cpu_seconds=cpu["seconds"],
    )
    work["stage_seconds"] = sum(
        work[k] for k in ("proposal_seconds", "relax_seconds", "fc_seconds", "cpu_seconds")
    )
    return dict(work)
