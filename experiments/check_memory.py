"""Check stored TACE peaks and time planning only. No calculator or candidate construction."""

import argparse
import gzip
import json
import statistics
import time
from pathlib import Path

import torch

from pusher import memory
from pusher.budget import estimate
from pusher.runtime import Config, Session
from pusher.structures import read_crystal

ROOT = Path(__file__).resolve().parents[1]


def compare(root=ROOT):
    data_dir = root / "docs/supercell"
    if not (data_dir / "force.jsonl").is_file():
        raise FileNotFoundError(
            "Supply a Pusher v1.4 checkout or extracted source archive with --source-root."
        )
    rows = []

    def add(name, predicted, measured):
        rows.append(
            dict(
                case=name,
                predicted=predicted,
                measured=measured,
                error_pct=[round(100 * (a / b - 1), 2) for a, b in zip(predicted, measured, strict=True)],
            )
        )

    forces = [json.loads(line) for line in (data_dir / "force.jsonl").read_text().splitlines()]
    forces.append(json.loads((data_dir / "force-128.json").read_text()))
    for r in forces:
        n, e = r["force_sites"], r["edges"]
        add(
            f"force-{r['sites']}",
            [*memory.graph_bytes(n, e), memory.host_bytes(0, n, e)],
            [r["cuda_peak_bytes"], r["cuda_reserved_bytes"], r["rss_high_water_kib"] * 1024],
        )

    def check_cell(name, n, parent, measured):
        peak = estimate(n, memory.neighbors(parent))
        add(name, [peak[k] for k in ("peak_vram_bytes", "reserved_vram_bytes", "peak_ram_bytes")], measured)

    for name, data in json.loads((data_dir / "screens.json").read_text()).items():
        r = data["measurement"]
        check_cell(
            name,
            r["sites"],
            dict(geometry=read_crystal(data_dir / f"{name}.vasp")),
            [r["allocated"], r["reserved"], r["peak_kib"] * 1024],
        )
    # A repeat has the same periodic neighbor count as the supplied original.
    run = json.loads(gzip.decompress((data_dir / "measurements.json.gz").read_bytes()))["extended"]["8192"][
        "rows"
    ][0]
    check_cell(
        "verified-108",
        run["sites"][0],
        json.loads((root / "examples/mp-1256/parent.json").read_bytes()),
        [run["cuda_peak_bytes"], run["cuda_reserved_bytes"], run["rss_high_water_kib"] * 1024],
    )
    return rows


def timing(session, path):
    parent = json.loads((path / "parent.json").read_bytes())
    budget = session.budget(parent)
    elapsed = []
    for _ in range(51):
        start = time.perf_counter_ns()
        session.budget(parent)
        elapsed.append((time.perf_counter_ns() - start) / 1000)
    return dict(
        parent=path.name,
        median_us=round(statistics.median(elapsed), 1),
        p95_us=round(sorted(elapsed)[48], 1),
        budget=budget,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path, nargs="*")
    parser.add_argument("--source-root", type=Path, default=ROOT, help="Pusher source with docs and examples")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    try:
        checks = compare(args.source_root)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    session = Session(Config(device=args.device, offline=True))
    device = torch.cuda.get_device_name(session.device) if session.device.type == "cuda" else "cpu"
    print(
        json.dumps(
            dict(
                device=device,
                units=["allocated_bytes", "reserved_bytes", "rss_bytes"],
                checks=checks,
                timings=[timing(session, p) for p in args.parents or [args.source_root / "examples/mp-1256"]],
            ),
            indent=2,
        )
    )
