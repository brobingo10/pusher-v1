"""Time fresh, serial Pusher CLI processes. Each arm uses its own source tree."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# First eight uninterrupted parents in release order with archived wall time <110 s.
BLOCKS = (
    ("mp-1207181", "mp-974882", "mp-977128", "mp-1096718"),
    ("mp-976061", "mp-1187004", "mp-1183948", "mp-1100442"),
)


def run(source, inputs, root, pid):
    crystal = inputs / pid / "input" / f"{pid}.vasp"
    time_cli(source, crystal, root, pid, parent_id=pid)


def time_cli(source, crystal, root, pid, *, parent_id=None):
    """Launch one uncached run. Reuse the installed environment and TACE file."""
    if not crystal.is_file() or not (source / "pusher/__main__.py").is_file():
        raise ValueError(f"Check source {source} and input {crystal}")
    out = root / pid
    if out.exists():
        raise FileExistsError(out)
    cmd = [
        sys.executable,
        "-m",
        "pusher",
        "generate",
        str(crystal),
        "--out",
        str(out),
        "--gpu",
        "0",
        "--offline",
        "--plain",
        "--debug",
        "--seed",
        "29",
        "--max-sites",
        "48",
    ]
    if parent_id is not None:
        cmd.extend(("--parent-id", parent_id))
    env = dict(os.environ, PYTHONPATH=str(source))
    root.mkdir(exist_ok=True, parents=True)
    print(root.name, pid, flush=True)
    with (root / f"{pid}.log").open("xb") as log:
        start = time.perf_counter()
        subprocess.run(cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        seconds = time.perf_counter() - start
    clock = {"pid": pid, "seconds": seconds, "command": cmd, "source": str(source)}
    (root / f"{pid}.json").write_text(json.dumps(clock, indent=2) + "\n")
    print(f"{seconds:.3f} s", flush=True)


def inspect(root, arm, pid):
    from experiments.adaptive_audit import adaptive_outcome
    from pusher import resume, verify
    from pusher.artifacts import load, sha

    out = root / arm / pid
    clock = load(root / arm / f"{pid}.json")
    report = verify(out)
    if report != resume(out) or clock["pid"] != pid:
        raise ValueError(f"Run identity mismatch at {out}")
    for name, digest in load(out / "manifest.json")["sha256"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Changed export {out / name}")
    if not all((out / f"parent/fc{k}/raw.npz").is_file() for k in (3, 4)):
        raise ValueError(f"Incomplete parent screen at {out}")
    skips = 0
    vetoes = 0
    groups = []
    for g in report["groups"]:
        path = out / "evaluation" / str(g["rep"])
        sizes = [k for k in (3, 4) if (path / f"fc{k}/raw.npz").is_file()]
        if sizes != g["force_cells"]:
            raise ValueError(f"Incorrect work accounting at {path}")
        if g.get("skipped_force_cells"):
            if arm != "adaptive" or (path / "fc4").exists() or g["decision"] == "qualified":
                raise ValueError(f"Invalid veto at {path}")
            skips += 1
        label = "rejected"
        if g["decision"] == "qualified":
            label = "strict" if g["strict"] else "tolerance_only"
        frozen, _, used4 = adaptive_outcome(path, g["geometry_sha256"])
        vetoes += not used4
        if label != (frozen if frozen in ("strict", "tolerance_only") else "rejected"):
            raise ValueError(f"Changed classification on fixed evidence at {path}")
        attempt = report["attempts"][g["rep"]]
        groups.append((sorted(g["members"]), attempt["sites"], attempt["verification_sites"], label))
    if arm == "adaptive" and vetoes != skips:
        raise ValueError(f"Wrong skip count at {out}")
    counts = report["counts"]
    return {
        "pid": pid,
        "arm": arm,
        "seconds": clock["seconds"],
        "parent": report["parent_decision"],
        "proposed": counts["proposed"],
        "steps": counts["steps"],
        "representatives": len(groups),
        "daughter_fc4": len(groups) - skips,
        "skipped": skips,
        "vetoes_on_fixed_evidence": vetoes,
        "strict": counts["strict"],
        "tolerance_only": counts["tolerance_only"],
        "groups": json.dumps(sorted(groups)),
    }


def summarize(root):
    """Audit the original and adaptive runs with this checkout, outside the timing interval."""
    from pusher.artifacts import load
    from pusher.results import write_csv

    rows = []
    arms = ("baseline", "adaptive")
    for block in BLOCKS:
        for pid in block:
            a, b = [load(root / arm / pid / "plan.json") for arm in arms]
            # v1.4 adds resource controls to the sampling plan.
            for plan in (a, b):
                plan.pop("pusher")
                for key, default in (
                    ("parent_copies", None),
                    ("max_force_sites", None),
                    ("vram_fraction", 0.85),
                ):
                    if plan.pop(key, default) != default:
                        raise ValueError(f"Unexpected {key} for {pid}")
            if a != b or a["max_sites"] != 48:
                raise ValueError(f"Different plans for {pid}")
            rows.extend(inspect(root, arm, pid) for arm in arms)
    write_csv(root / "timings.csv", rows)
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    matched = [(a, b) for a, b in pairs if a["groups"] == b["groups"] and a["parent"] == b["parent"]]
    for name, subset in (("All", pairs), ("Same groups, sizes and outcomes", matched)):
        if subset:
            baseline, adaptive = [sum(r["seconds"] for r in arm) for arm in zip(*subset, strict=True)]
            print(f"{name} ({len(subset)} pairs) baseline {baseline:.3f} s, adaptive {adaptive:.3f} s")
            print(f"{baseline / adaptive:.3f}× speedup, {1 - adaptive / baseline:.2%} elapsed time saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("inputs", type=Path, help="Release raw input tree (98_publish/data/fresh)")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        choices=range(6),
        default=range(6),
        help="0 warmup, 1–4 timed blocks in ABBA order, 5 CPU audit and CSV",
    )
    args = parser.parse_args()
    for step in args.steps:
        if step == 5:
            summarize(args.out)
            continue
        arm = ("warmup", "baseline", "adaptive", "adaptive", "baseline")[step]
        source = Path(__file__).resolve().parents[1] if arm == "adaptive" else args.baseline.resolve()
        cases = ("mp-1224680",) if step == 0 else BLOCKS[(step - 1) // 2]
        for pid in cases:
            run(source, args.inputs.resolve(), args.out.resolve() / arm, pid)


if __name__ == "__main__":
    main()
