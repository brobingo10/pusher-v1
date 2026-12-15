"""Compare the fresh seed-29 control with the published 13-parent validation subset."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from pusher.artifacts import load, save, sha

from .analysis import write_csv
from .data import V1, cohort, release


def historical(name):
    with (V1 / "docs/evidence" / (name + ".csv")).open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if (r["study"], r["cohort"], r["seed"], r["method"])
            == ("primary", "multiple", "29", "portfolio-joint")
        ]


def evaluate(root=Path("results/labeled"), report=Path("reports/physical-s29")):
    parents = cohort(release("validation"), "multiple")
    attempts = {(r["parent"], int(r["draw"])): r for r in historical("attempts")}
    totals = {r["parent"]: r for r in historical("families")}
    if set(totals) != set(parents) or len(attempts) != 4 * len(parents):
        raise ValueError("Different historical cohort")
    comparison = load(report / "comparison.json")
    if comparison["methods"] != ["v1", "pes"] or comparison.get("prefix") is not None:
        raise ValueError("Expected the full primary comparison")
    current = comparison["multiple"]["29"]["totals"]
    rows = []
    for pid in parents:
        folder = root / "v1/s29" / pid
        proofs = load(folder / "report.json")
        if load(folder / "cpu.json")["report_sha256"] != sha(folder / "report.json"):
            raise ValueError("Changed report")
        strict = {i for g in proofs["groups"] if g["strict"] for i in g["members"]}
        draws = load(folder / "draws.json")["draws"]
        for i, (d, a) in enumerate(zip(draws, proofs["attempts"], strict=True)):
            ref = attempts[pid, i]
            selection = d["selection"]
            order = [x for v in selection["generation_matrix"] for x in v]
            if (
                selection["mode_ids"] != list(map(int, ref["mode_ids"].split()))
                or order != list(map(int, ref["hnf"].split()))
                or int(ref["sites"]) != a["sites"]
            ):
                raise ValueError("Historical mode or cell mismatch")
            rows.append(
                dict(
                    parent=pid,
                    draw=i,
                    formula=ref["formula"],
                    matched=True,
                    past_strict=ref["strict"] == "True",
                    fresh_strict=i in strict,
                    past_status=ref["status"],
                    fresh_status=a["status"],
                    past_steps=int(ref["steps"]),
                    fresh_steps=a["steps"],
                    past_delta_mev_atom=float(ref["delta_mev_atom"]),
                    fresh_delta_mev_atom=a["relaxed_mev_atom"],
                )
            )
    metrics = ("strict", "strict_draws", "strict_parents", "multiple_strict", "steps", "nominal_atom_calls")
    old = {k: sum(int(r[k]) for r in totals.values()) for k in metrics}
    old["qualified"] = sum(int(r["qualifying"]) for r in totals.values())
    methods = {m: {k: t[k] for k in old} for m, t in current.items()}
    summary = dict(
        parents=len(parents),
        matched_cells_modes=len(rows),
        published=old,
        fresh=methods,
        strict_transitions=dict(Counter(f"{r['past_strict']} to {r['fresh_strict']}" for r in rows)),
        parents_with_changed_counts=sum(
            int(totals[pid]["strict"]) != load(root / "v1/s29" / pid / "report.json")["counts"]["strict"]
            for pid in parents
        ),
    )
    save(report / "history.json", summary)
    write_csv(report / "history.csv", rows)
    print(summary)


if __name__ == "__main__":
    evaluate()
