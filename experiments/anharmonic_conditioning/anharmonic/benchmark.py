"""Matched proposal timings including Portfolio and inference, excluding input and export I/O.

Warm all models on the same validation example. Rotate their order by parent.
Time only calls to the integrated sampler. On CPU process time provides a
second measurement less sensitive to other users of the machine.
"""

from __future__ import annotations

import argparse
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pusher.artifacts import bind, load, save
from pusher.runtime import JOINT, Config, Session
from pusher.sampling import sample
from pusher.validation import parent_seed
from pusher_selector.sample import screened_parent

from .analysis import write_csv
from .cost import probe_cost
from .data import TACE, cohort, parent_order, release
from .propose import assert_matched, timer
from .radial import RadialSession
from .sampling import ConditionedSession
from .statistics import paired_means, weights_for_clusters

ARMS = {
    "v1": (JOINT, None),
    "no_probes": (Path("models/joint-pes.pt"), "no-probes"),
    "pes": (Path("models/joint-pes.pt"), "measured"),
    "mixed": (Path("models/joint-pes-mixed.pt"), "measured"),
    "estimated": (Path("models/joint-pes-estimated.pt"), "measured"),
    "quartic": (JOINT, "measured"),
}


def session(name, device, threads):
    path, control = ARMS[name]
    config = Config(
        device=device, threads=threads, samples=4, strategy="portfolio", checkpoint=path, tace=TACE
    )
    if name == "v1":
        model = Session(config)
    elif name == "quartic":
        model = RadialSession(config)
    else:
        model = ConditionedSession(config, control=control)
    _ = model.model, model.identity
    return model


def timed(model, parent, catalog, seed):
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    t0 = timer(model.device)
    start_cpu = time.process_time()
    draws, reason = sample(model, parent, catalog, seed)
    end = timer(model.device)
    cpu = time.process_time() - start_cpu
    if reason or len(draws) != 4:
        raise ValueError("Expected four validation starts")
    work = dict(probe_cost(model.identity, draws))
    if model.device.type == "cuda":
        work["peak_bytes"] = torch.cuda.max_memory_allocated(model.device)
    return draws, dict(work, seconds=end - t0, cpu_seconds=cpu)


def measure(r, pid, order, models, seed):
    data, draws = [], {}
    source = r.folder(pid)
    parent, catalog, _ = screened_parent(source)
    for i, name in enumerate(order):
        draws[name], work = timed(models[name], parent, catalog, parent_seed(seed, pid))
        data.append(dict(parent=pid, formula=r.ledger[pid]["formula"], arm=name, position=i, **work))
    for batch in draws.values():
        assert_matched(batch, draws["v1"])
    return data


def summary(rows, arms):
    grouped = {name: [row for row in rows if row["arm"] == name] for name in arms}
    clusters = [r["formula"] for r in grouped["v1"]]
    w = weights_for_clusters(clusters)

    def values(name, key):
        return np.asarray([r[key] for r in grouped[name]])

    info = {}
    for name in arms:
        if [r["parent"] for r in grouped["v1"]] != [r["parent"] for r in grouped[name]]:
            raise ValueError("Bad timing alignment")
        total = Counter()
        for r in grouped[name]:
            total.update(
                {
                    k: r[k]
                    for k in ["probes", "probe_atoms", "networks", "encodings", "seconds", "cpu_seconds"]
                }
            )
        stats = {}
        for key in ("seconds", "cpu_seconds"):
            a, b = values("v1", key), values(name, key)
            stats[key] = dict(
                median=float(np.median(b)),
                p90=float(np.percentile(b, 90)),
                ratio=float(b.sum() / a.sum()),
                paired_per_parent=paired_means(a, b, clusters, weights=w),
            )
        info[name] = dict(total=dict(total), **stats)
    return info


def run(args):
    r = release("validation")
    pids = parent_order(args.seed, cohort(r, "labeled"))
    models = {name: session(name, args.device, args.threads) for name in args.arms}
    cpu = platform.processor()
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpu_info.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    plan = dict(
        inputs=r.identity,
        cohort="labeled",
        seed=args.seed,
        parents=pids,
        arms=args.arms,
        cpu=cpu,
        sessions={n: m.identity for n, m in models.items()},
        warmup="mp-1256",
    )
    bind(args.cache / "plan.json", plan)
    warm = measure(r, plan["warmup"], args.arms, models, args.seed)
    rows = []
    for i, pid in enumerate(pids):
        j = i % len(args.arms)
        order = args.arms[j:] + args.arms[:j]
        path = args.cache / (pid + ".json")
        if not path.exists():
            bind(path, measure(r, pid, order, models, args.seed))
        measurements = load(path)
        if [r["arm"] for r in measurements] != order or any(r["parent"] != pid for r in measurements):
            raise ValueError("Changed timing records")
        rows.extend(measurements)
        print(pid, {r["arm"]: round(r["seconds"], 3) for r in measurements})
    report = dict(plan=plan, warmup=warm, methods=summary(rows, args.arms))
    save(args.report, report)
    write_csv(args.report.with_suffix(".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=29)
    p.add_argument("--cache", type=Path, default=Path("results/benchmark-cpu"))
    p.add_argument("--report", type=Path, default=Path("reports/benchmark-cpu.json"))
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=[k for k in ARMS if k != "quartic"])
    args = p.parse_args()
    if "v1" not in args.arms or len(set(args.arms)) != len(args.arms):
        p.error("Use distinct methods and include v1")
    run(args)
