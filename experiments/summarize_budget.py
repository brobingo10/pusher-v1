"""Summarize paired arms with the standard library. Optional matching uses Pusher."""

import argparse
import csv
import gzip
import json
import sys
from hashlib import sha256
from pathlib import Path


def collect(directory):
    settings = json.loads((directory / "settings.json").read_bytes())
    rows = []
    for line in (directory / "measurements.jsonl").read_text().splitlines():
        row = json.loads(line)
        if settings["physical"]:
            raw = (directory / row["parent"] / "report.json").read_bytes()
            report = json.loads(raw)
            if sha256(raw).hexdigest() != row["report_sha256"] or any(
                row[key] != value for key, value in (report["counts"] | report["supercell_budget"]).items()
            ):
                raise ValueError(f"Changed physical report for {row['parent']}")
            row["status"] = [attempt["status"] for attempt in report["attempts"]]
            row["strict_representatives"] = [
                dict(
                    attempt=report["attempts"][d["rep"]],
                    endpoint=json.loads((directory / row["parent"] / d["record"]).read_bytes()),
                    **{
                        k: d[k] for k in ("rep", "members", "geometry_sha256", "delta_mev_atom", "minima_thz")
                    },
                )
                for d in report["daughters"]
            ]
        rows.append(row)
    return dict(settings=settings, rows=rows)


def compare(panels):
    """Pool strict endpoints across runs and reapply the v1.3 physical grouping rule."""
    from pusher import deduplication

    labels, attempts, endpoints = [], [], []
    for panel, arms in panels.items():
        for arm, data in arms.items():
            for row in data["rows"]:
                for d in row.get("strict_representatives", []):
                    labels.append(dict(panel=panel, arm=arm, parent=row["parent"], draw=d["rep"] + 1))
                    attempts.append(dict(d["attempt"], draw=len(attempts), status="candidate"))
                    endpoints.append(d["endpoint"])
    groups, evidence = deduplication.group(attempts, endpoints)
    return dict(protocol=deduplication.PROTOCOL, labels=labels, groups=groups, **evidence)


def check(arms):
    reference = None
    for name, arm in arms.items():
        cfg, rows = arm["settings"], arm["rows"]
        parents = [r["parent"] for r in rows]
        if not parents or parents != cfg["parents"] or len(set(parents)) != len(parents):
            raise ValueError(f"Missing, repeated or reordered parent in {name}")
        fixed = {k: v for k, v in cfg.items() if k not in ("max_sites", "max_force_sites", "parent_copies")}
        pair = fixed, [(r["screen_sha256"], r["parent_sites"], r["seed"]) for r in rows]
        if reference is not None and reference != pair:
            raise ValueError(f"Unpaired settings or inputs for {name}")
        reference = pair
        for r in rows:
            n = r["parent_sites"]
            policy = cfg["max_sites"]
            if "resources" in r:
                from pusher.budget import resolve

                expected = resolve(
                    n,
                    policy,
                    cfg["parent_copies"],
                    cfg["max_force_sites"],
                    resources=r["resources"],
                    vram_fraction=cfg["vram_fraction"],
                )
                if any(r[key] != val for key, val in expected.items()):
                    raise ValueError(f"Changed resource budget in {name} for {r['parent']}")
                request, cap = expected["requested_sites"], expected["max_sites"]
            else:
                request = max(48, n * cfg["parent_copies"]) if policy == "auto" else policy
                cap = min(request, cfg["max_force_sites"] // 64)
            if (
                r["policy"] != policy
                or r["requested_sites"] != request
                or r["max_sites"] != cap
                or r["max_force_sites"] != cfg["max_force_sites"]
                or r["max_index"] != cap // n
                or r["largest_force_cell_sites"] != (cap // n) * n * 64
                or len(r["sites"]) != r["proposed"]
                or r["proposed"] not in (0, cfg["samples"])
                or any(s % n or not n <= s <= cap for s in r["sites"])
                or not 0 <= r["distinct_cells"] <= r["proposed"]
                or bool(r["reason"]) == bool(r["proposed"])
            ):
                raise ValueError(f"Invalid budget or draws in {name} for {r['parent']}")
            if cfg["physical"] and (
                not 0 <= r["strict"] <= r["qualified"] <= r["representatives"] <= r["proposed"]
                or len(r["strict_representatives"]) != r["strict"]
                or any(min(d["minima_thz"]) < 0 for d in r["strict_representatives"])
            ):
                raise ValueError(f"Invalid discovery counts in {name} for {r['parent']}")


def summary(panel, name, rows):
    def total(key):
        return sum(row[key] for row in rows)

    sites = [s for r in rows for s in r["sites"]]
    physical = "strict" in rows[0]
    return dict(
        panel=panel,
        arm=name,
        parents=len(rows),
        covered=sum(bool(r["proposed"]) for r in rows),
        proposals=len(sites),
        cells=total("distinct_cells"),
        above48=sum(s > 48 for s in sites),
        total_sites=sum(sites),
        qualified=total("qualified") if physical else None,
        strict=total("strict") if physical else None,
        strict_parents=sum(r["strict"] > 0 for r in rows) if physical else None,
        atom_evaluations=total("nominal_atom_evaluations") if physical else None,
        wall_s=round(total("wall_s"), 2),
        cpu_s=round(total("cpu_s"), 2),
        peak_rss_gib=round(max(r["rss_high_water_kib"] for r in rows) / 2**20, 3),
        cuda_gib=round(max(r["cuda_peak_bytes"] for r in rows) / 2**30, 3) if physical else None,
        reserved_gib=round(max(r["cuda_reserved_bytes"] for r in rows) / 2**30, 3) if physical else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="portable .json.gz measurements")
    parser.add_argument("--collect", type=Path, help="build archive from ROOT/PANEL/ARM/measurements.jsonl")
    parser.add_argument("--matches", type=Path, help="compare all strict structures using installed Pusher")
    args = parser.parse_args()
    if args.collect:
        panels = {}
        for path in sorted(args.collect.glob("*/*/measurements.jsonl")):
            arm = path.parent
            panels.setdefault(arm.parent.name, {})[arm.name] = collect(arm)
    else:
        panels = json.loads(gzip.decompress(args.archive.read_bytes()))
    if not panels:
        parser.error("no benchmark arms found")
    writer = None
    for panel, arms in panels.items():
        check(arms)
        for name, arm in arms.items():
            result = summary(panel, name, arm["rows"])
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=result, lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
    if args.collect:
        raw = json.dumps(panels, separators=(",", ":"), allow_nan=False).encode()
        args.archive.write_bytes(gzip.compress(raw, mtime=0))
    if args.matches:
        args.matches.write_text(json.dumps(compare(panels), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
