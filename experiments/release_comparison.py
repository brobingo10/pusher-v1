"""Small paired v1.3 / v1.4 CLI comparison on the two bundled raw structures."""

import argparse
import json
from pathlib import Path

from .adaptive_benchmark import time_cli

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {"ZrIr": ("ZrIr.cif", None), "HoGa2": ("POSCAR", "mp-1256")}
ORDER = (("ZrIr", "v1.3"), ("ZrIr", "v1.4"), ("HoGa2", "v1.4"), ("HoGa2", "v1.3"))


def totals(rows):
    """Include the time of every parent, even when the search has no successes."""
    seconds = sum(row["seconds"] for row in rows)
    strict = sum(row["strict"] for row in rows)
    return dict(seconds=seconds, strict=strict, seconds_per_strict=seconds / strict if strict else None)


def _outcome(decision, minima):
    if decision != "qualified":
        return "rejected"
    if len(minima) != 4:
        raise ValueError("Incomplete qualified measurement")
    return "strict" if min(minima) >= 0 else "tolerance_only"


def decisions(row):
    """Use the draw set, since a tied representative can have a different index."""
    return {tuple(g["members"]): g["outcome"] for g in row["groups"]}


def _fixed(folder, original, *, parent=False):
    """Rebuild the integrated meshes on the original signed forces. Never read a cached mesh."""
    from pusher import physics
    from pusher.artifacts import load

    from .mesh_benchmark import compare_cells, run

    before = load(folder / ("screen.json" if parent else "verification.json"))
    result, _, direct = run(folder, physics, check=True, adaptive=True)
    cells = result["cells"]
    same = compare_cells(before["cells"][: len(cells)], cells)
    decision = direct["decision"]
    if parent:
        if (decision, result["reason"]) != (before["decision"], before["reason"]):
            raise ValueError(f"Changed parent screen at {folder}")
    else:
        minima = [m["minimum_frequency_thz"] for c in cells for m in (c["half_mesh"], c)]
        if _outcome(decision, minima) != original:
            raise ValueError(f"Changed strict or tolerance-only membership at {folder}")
    return dict(
        **same,
        cells=len(cells),
        decision=decision,
        original_decision=before["decision"],
        direct_delta_thz=direct["max_delta_thz"],
    )


def _inspect(out, arm, attempts, endpoints, labels):
    from pusher import resume, verify
    from pusher.artifacts import load, sha

    clock = load(out.with_suffix(".json"))
    if clock["pid"] != out.name or clock["seconds"] <= 0:
        raise ValueError(f"Invalid clock for {out}")
    for name, digest in load(out / "manifest.json")["sha256"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Changed export {out / name}")
    report = resume(out)
    row = dict(
        seconds=clock["seconds"],
        report_sha256=sha(out / "report.json"),
        parent=report["parent_decision"],
        groups=[],
        **report["counts"],
    )
    if arm == "v1.3":
        row["fixed_parent"] = _fixed(out / "parent", None, parent=True)
    elif verify(out) != report or report["supercell_budget"]["max_sites"] != 48:
        raise ValueError(f"Changed verification or budget at {out}")
    for g in report["groups"]:
        i = g["rep"]
        folder = out / "evaluation" / str(i)
        actual = [k for k in (3, 4) if (folder / f"fc{k}/raw.npz").exists()]
        if actual != g["force_cells"] or (actual == [3] and (folder / "fc4").exists()):
            raise ValueError(f"Unaccounted force cell at {folder}")
        outcome = _outcome(g["decision"], g["minima_thz"])
        item = dict(
            rep=i,
            members=sorted(g["members"]),
            decision=g["decision"],
            outcome=outcome,
            reason=g["reason"],
            cells=actual,
            minima_thz=g["minima_thz"],
        )
        if arm == "v1.3":
            item["fixed"] = _fixed(folder, outcome)
        row["groups"].append(item)
    for d in report["daughters"]:
        i = d["rep"]
        labels.append([arm, i])
        attempts.append(dict(report["attempts"][i], draw=len(attempts), status="candidate"))
        endpoints.append(load(out / d["record"]))
    row["daughter_fc4"] = sum(4 in g["cells"] for g in row["groups"])
    if row["strict"] != sum(g["outcome"] == "strict" for g in row["groups"]):
        raise ValueError(f"Invalid strict count at {out}")
    return row


def audit(root):
    from pusher import deduplication
    from pusher.artifacts import load, save, sha

    arms = ("v1.3", "v1.4")
    pairs = {}
    for name, (file, _) in EXAMPLES.items():
        print(f"Checking {name}", flush=True)
        pair = pairs[name] = {}
        attempts, endpoints, labels, starts = [], [], [], []
        for arm in arms:
            out = root / arm / name
            plan = load(out / "plan.json")
            if plan.pop("pusher") != arm[1:] + ".0" or plan["max_sites"] != 48 or plan["samples"] != 4:
                raise ValueError(f"Wrong version or budget at {out}")
            if plan["source"]["structure_sha256"] != sha(ROOT / "examples" / file):
                raise ValueError(f"Wrong input at {out}")
            if arm == "v1.3":
                pair["plan"] = plan
            elif plan != dict(pair["plan"], max_force_sites=None, parent_copies=None, vram_fraction=0.85):
                raise ValueError(f"Unmatched plans for {name}")
            starts.append(load(out / "draws.json")["draws"])
            pair[arm] = _inspect(out, arm, attempts, endpoints, labels)
        pair["identical_proposals"] = sum(a == b for a, b in zip(*starts, strict=True))
        pair["same_membership_and_outcomes"] = decisions(pair["v1.3"]) == decisions(pair["v1.4"])
        pair["same_parent_decision"] = pair["v1.3"]["parent"] == pair["v1.4"]["parent"]
        groups, _ = deduplication.group(attempts, endpoints)
        pair["pooled_strict_groups"] = [[labels[i] for i in g["members"]] for g in groups]
    summary = {arm: totals([p[arm] for p in pairs.values()]) for arm in arms}
    save(root / "comparison.json", dict(order=ORDER, totals=summary, pairs=pairs))
    print(json.dumps(summary, indent=2))


def fixed_sampling(root):
    """Isolate generation from differences in freshly computed parent force constants."""
    from tempfile import TemporaryDirectory

    import numpy as np

    from pusher import Config, generate
    from pusher.artifacts import load, save

    def choices(draw):
        s = draw["selection"]
        return s["generation_matrix"], s["mode_ids"], draw["v1_ids"]

    rows = {}
    for name, (_, parent_id) in EXAMPLES.items():
        source = root / "v1.3" / name
        old = load(source / "draws.json")
        fresh = load(root / "v1.4" / name / "draws.json")
        cfg = Config(device="cuda:0", max_sites=48, seed=29, parent_id=parent_id, offline=True)
        with TemporaryDirectory() as tmp:
            frozen = generate(source / "parent", tmp, config=cfg, proposals_only=True)
        pairs = list(zip(old["draws"], fresh["draws"], strict=True))
        rows[name] = dict(
            original_screen=old["condition_sha256"],
            fresh_screen=fresh["condition_sha256"],
            original_spectrum=old["spectrum_sha256"],
            fresh_spectrum=fresh["spectrum_sha256"],
            proposals=len(pairs),
            identical_on_frozen_screen=sum(
                a == b for a, b in zip(old["draws"], frozen["draws"], strict=True)
            ),
            identical_choices_on_fresh_screens=sum(choices(a) == choices(b) for a, b in pairs),
            max_coordinate_delta_angstrom=max(
                float(
                    np.max(np.abs(np.subtract(a["final_cartesian_angstrom"], b["final_cartesian_angstrom"])))
                )
                for a, b in pairs
                if choices(a) == choices(b)
            )
            if any(choices(a) == choices(b) for a, b in pairs)
            else None,
        )
    save(root / "sampling.json", rows)
    print(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Trusted v1.3 checkout (5695ca2)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        choices=range(1, 7),
        default=range(1, 7),
        help="1–4 time one CLI process each, 5 audits on CPU, 6 resamples the saved screens on CUDA",
    )
    args = parser.parse_args()
    if not (ROOT / "examples").is_dir():
        parser.error("Run the comparison from a Pusher checkout or extracted source archive.")
    root = args.out.resolve()
    for step in args.steps:
        if step == 5:
            audit(root)
            continue
        if step == 6:
            fixed_sampling(root)
            continue
        name, arm = ORDER[step - 1]
        file, parent_id = EXAMPLES[name]
        source = args.baseline.resolve() if arm == "v1.3" else ROOT
        time_cli(source, ROOT / "examples" / file, root / arm, name, parent_id=parent_id)


if __name__ == "__main__":
    main()
