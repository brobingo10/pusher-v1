"""Check evidence, pair exact draws and summarize verified minima and costs."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from pusher.artifacts import load, save, sha
from pusher.pipeline import _read_run
from pusher.runtime import JOINT_SHA, SELECTOR_SHA
from pusher.validation import parent_seed
from pusher_model.release_geometry import _Geometries
from scipy.optimize import linear_sum_assignment

from .cost import cost_record
from .data import ROOT, cohort, parent_order, release
from .decompose import soft, soft_rms
from .propose import assert_matched
from .statistics import RESAMPLES, interval, paired_means, weights_for_clusters

COSTS = (
    "calls",
    "atom_calls",
    "probes",
    "probe_atoms",
    "relax",
    "relax_atoms",
    "endpoint",
    "endpoint_atoms",
    "precheck_calls",
    "precheck_atoms",
    "proposal_seconds",
    "relax_seconds",
    "fc_seconds",
    "cpu_seconds",
    "stage_seconds",
    "force_seconds",
    "steps",
    "nominal_calls",
    "nominal_atom_calls",
)
MODELS = {
    "pes": ("scaled_vector", "measured", "joint-pes.pt"),
    "mixed": ("scaled_mix", "measured", "joint-pes-mixed.pt"),
    "estimated": ("scalar", "estimated", "joint-pes-estimated.pt"),
    "masked": ("masked", "measured", "joint-pes-masked.pt"),
    "quartic": ("quartic", "measured", None),
}


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def ratio_interval(x, y):
    keep = y > 0
    return dict(
        interval=interval(x[keep] / y[keep]) if keep.any() else None, valid_bootstraps=int(keep.sum())
    )


def efficiency(base, new, target, weights):
    """Ratio of sums. Preserve all failed calls even on parents with no hit."""
    n = len(base)
    result = {}
    for cost in COSTS:
        a, b = (np.array([[r[cost], r[target]] for r in rows], dtype=float) for rows in (base, new))
        if a.shape != (n, 2) or b.shape != (n, 2):
            raise ValueError("Mismatched efficiency pairs")
        ac, ah = (weights @ a).T
        bc, bh = (weights @ b).T
        vals = [m[:, 0].sum() / m[:, 1].sum() if m[:, 1].sum() else None for m in (a, b)]
        result[cost] = dict(
            baseline=vals[0],
            conditioned=vals[1],
            baseline_ci=ratio_interval(ac, ah),
            conditioned_ci=ratio_interval(bc, bh),
            ratio=vals[1] / vals[0] if vals[0] and vals[1] is not None else None,
            ratio_ci=ratio_interval(bc * ah, np.where(ah > 0, ac * bh, 0)),
        )
    return result


def distinct(keys, matcher):
    """Greedy equivalence in the supplied order, including across repeated budgets."""
    accepted = []
    for key in keys:
        if not any(matcher.same(key, old) for old in accepted):
            accepted.append(key)
    return accepted


def correspondence(left, right, matcher):
    """Match indices one-to-one even for non-transitive structure tolerances."""
    if not left or not right:
        return []
    table = np.array([[matcher.same(a, b) for b in right] for a in left], dtype=int)
    i, j = linear_sum_assignment(-table)
    return [(int(a), int(b)) for a, b in zip(i, j, strict=True) if table[a, b]]


def overlap(left, right, matcher):
    return len(correspondence(left, right, matcher))


def draw_transitions(runs, info, matcher):
    """Count matched outcomes, keeping duplicates separate from the primary distinct count."""
    (base, original, old, _), (new, modified, after, _) = runs
    transitions = []
    for i, (a, b) in enumerate(zip(original["attempts"], modified["attempts"], strict=True)):
        left, right = old.get(i, {}), after.get(i, {})
        both = "rep" in left and "rep" in right
        shared = bool(both and matcher.same(left["geometry_sha256"], right["geometry_sha256"]))
        x, y = soft(base[i]), soft(new[i])
        cosine = (x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y))
        before_hit, after_hit = left.get("strict", False), right.get("strict", False)
        if before_hit and after_hit:
            change = "same_strict" if shared else "different_strict"
        elif before_hit:
            change = "lost_strict"
        elif after_hit:
            change = "gained_strict"
        else:
            change = "neither_strict"
        transitions.append(
            dict(
                **info,
                draw=i,
                sites=a["sites"],
                v1=a["status"],
                alternative=b["status"],
                change=change,
                both_candidates=both,
                matched_candidates=shared,
                rms_change=float(soft_rms(y) - soft_rms(x)),
                angle_degrees=float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))),
                initial_change_mev=b["raw_mev_atom"] - a["raw_mev_atom"],
                final_change_mev=b["relaxed_mev_atom"] - a["relaxed_mev_atom"],
                step_change=b["steps"] - a["steps"],
            )
        )
    return transitions


def transitions_summary(items):
    counts = Counter(x["change"] for x in items)
    lower = [x for x in items if x["initial_change_mev"] < -0.01]
    return dict(
        draws=len(items),
        changes=dict(counts),
        common_candidates=sum(x["both_candidates"] for x in items),
        equivalent_candidates=sum(x["matched_candidates"] for x in items),
        lower_by_more_than_point01_mev=len(lower),
        lower_changes=dict(Counter(x["change"] for x in lower)),
        median_step_change=float(np.median([x["step_change"] for x in items])) if items else None,
    )


def check_study(r, folder, name, seed, ids, *, samples=4):
    meta = load(folder / "study.json")
    if (
        meta["data"] != r.identity
        or meta["seed"] != seed
        or meta["cohort"] != name
        or meta["parents"] != ids
        or meta["strategy"] != "portfolio"
        or meta["selector_sha256"] != SELECTOR_SHA
        or samples not in (1, 4)
        or meta["samples"] != samples
        or meta["max_sites"] != 48
        or meta["temperature"] != 1.0
        or meta["diversity"] != 1.0
    ):
        raise ValueError("Unexpected physical comparison plan")
    return meta


def check_run(r, folder, pid, meta):
    plan, batch = _read_run(folder)
    for key, value in meta.items():
        if key not in ("data", "cohort", "parents", "seed") and plan[key] != value:
            raise ValueError(f"Unexpected {key} at {folder}")
    if (
        plan["seed"] != parent_seed(meta["seed"], pid)
        or plan["source"]["screen_sha256"] != r.ledger[pid]["screen_sha256"]
    ):
        raise ValueError("Parent or sampling seed mismatch")
    report = load(folder / "report.json")
    draws, attempts = batch["draws"], report["attempts"]
    if (
        len(attempts) != len(draws)
        or report["counts"]["proposed"] != len(draws)
        or report["counts"]["requested"] != meta["samples"]
    ):
        raise ValueError("Mismatched attempts")
    by_draw = {}
    for g in report["groups"]:
        complete = g["decision"] == "qualified"
        if complete:
            if len(g["minima_thz"]) != 4 or not g["replay"]["full_grid"]:
                raise ValueError("Missing endpoint evidence")
        if g["strict"] != (complete and min(g["minima_thz"]) >= 0):
            raise ValueError("Incorrect strict flag")
        loc = folder / "evaluation" / str(g["rep"])
        if sha(loc / "verification.json") != g["verification_sha256"]:
            raise ValueError("Changed verification evidence")
        for member in g["members"]:
            if member in by_draw or attempts[member]["status"] != g["decision"]:
                raise ValueError("Inconsistent membership")
            by_draw[member] = g
    if report["counts"]["strict"] != sum(g["strict"] for g in report["groups"]) or report["counts"][
        "strict_draws"
    ] != sum(g["strict"] for g in by_draw.values()):
        raise ValueError("Inconsistent strict totals")
    return draws, report, by_draw, cost_record(folder, plan, draws, report)


def summarize_arm(folder, run, info, matcher, references, draws_out, groups_out):
    draws, report, by_draw, cost = run
    attempts = report["attempts"]
    outcomes = Counter({**report["counts"], **cost})
    outcomes.update(
        strict_parents=int(outcomes["strict"] > 0),
        multiple_strict=int(outcomes["strict"] > 1),
        qualifying_parents=int(outcomes["qualified"] > 0),
        tolerance_only=outcomes["qualified"] - outcomes["strict"],
        raw_below=sum(a["raw_mev_atom"] < 0 for a in attempts),
        raw_deep=sum(a["raw_mev_atom"] < -1 for a in attempts),
        nonconverged=sum(a["status"] == "nonconverged" for a in attempts),
        parent_returns=sum(a["status"] == "parent_equivalent" for a in attempts),
        not_lower=sum(a["status"] == "not_lower" for a in attempts),
        inconclusive=sum(g["decision"] == "inconclusive" for g in report["groups"]),
    )
    for i, (a, draw) in enumerate(zip(attempts, draws, strict=True)):
        g = by_draw.get(i, {})
        u = soft(draw)
        draws_out.append(
            dict(
                **info,
                **a,
                rep=g.get("rep"),
                strict=g.get("strict", False),
                mode_ids=" ".join(map(str, draw["selection"]["mode_ids"])),
                source_seed=draw["seed"],
                probes=draw.get("force_probe_evaluations", 0),
                probe_atoms=draw.get("force_probe_atoms", 0),
                network_evaluations=draw["network_evaluations"],
                soft_rms=soft_rms(u),
                soft_peak=np.linalg.norm(u, axis=1).max(),
            )
        )
    strict, qualified = [], []
    for g in report["groups"]:
        loc = folder / "evaluation" / str(g["rep"])
        item = load(loc / "relaxed.json")
        key = matcher.add(item["geometry"], g["geometry_sha256"])
        hits = [ref for ref in references if matcher.same(key, ref)] if g["decision"] == "qualified" else []
        if g["decision"] == "qualified":
            qualified.append(key)
            if g["strict"]:
                strict.append(key)
        groups_out.append(
            dict(
                **info,
                representative=g["rep"],
                members=" ".join(map(str, g["members"])),
                sites=attempts[g["rep"]]["sites"],
                decision=g["decision"],
                reason=g["reason"],
                strict=g["strict"],
                archived=bool(hits),
                geometry_sha256=key,
                verification_sha256=g["verification_sha256"],
                **dict(
                    zip(
                        ("fc3_q16", "fc3_q32", "fc4_q16", "fc4_q32"),
                        g["minima_thz"] or [None] * 4,
                        strict=True,
                    )
                ),
                replay_max_delta_thz=(g["replay"] or {}).get("max_delta_thz"),
            )
        )
    outcomes.update(
        archive_matches=overlap(strict, references, matcher),
        new_strict=sum(not any(matcher.same(key, ref) for ref in references) for key in strict),
    )
    return dict(outcomes), strict, qualified


def paired_report(records, arms, *, pooled=False):
    base, new = ([r[arm] for r in records] for arm in arms)
    structures = ["strict", "qualified", "archive_matches", "new_strict", "strict_parents", "multiple_strict"]
    if not pooled:
        structures += [
            "strict_draws",
            "qualified_draws",
            "raw_below",
            "raw_deep",
            "nonconverged",
            "representatives",
            "steps",
            "calls",
            "atom_calls",
        ]
    ids = [r["formula"] for r in records]
    weights = weights_for_clusters(ids)
    totals = {}
    for arm, rows in zip(arms, (base, new), strict=True):
        t = Counter()
        for row in rows:
            t.update(row)
        totals[arm] = dict(t)
    return dict(
        parent_budgets=len(base),
        formulas=len(set(ids)),
        resamples=RESAMPLES,
        totals=totals,
        paired={
            k: paired_means([r[k] for r in base], [r[k] for r in new], ids, weights=weights)
            for k in structures
        },
        strict_per_parent_wins=sum(b["strict"] > a["strict"] for a, b in zip(base, new, strict=True)),
        strict_per_parent_losses=sum(b["strict"] < a["strict"] for a, b in zip(base, new, strict=True)),
        strict_overlap=sum(r["overlap"] for r in records),
        per_strict=efficiency(base, new, "strict", weights),
        per_qualified=efficiency(base, new, "qualified", weights),
    )


def pooled_arm(records, arm, matcher, references):
    counts = Counter()
    for item in records:
        counts.update(item[arm])
    sets = {
        k: distinct([x for row in records for x in row["keys"][arm][k]], matcher)
        for k in ("strict", "qualified")
    }
    # Physical work is charged for every independent budget. Only the discovery
    # totals and coverage are merged across seeds. These are not new 12-draw schedules.
    merged = {k: counts[k] for k in (*COSTS, "proposed", "strict_draws")}
    merged.update(
        strict=len(sets["strict"]),
        qualified=len(sets["qualified"]),
        strict_parents=int(bool(sets["strict"])),
        multiple_strict=int(len(sets["strict"]) > 1),
        archive_matches=overlap(sets["strict"], references, matcher),
        new_strict=sum(not any(matcher.same(x, r) for r in references) for x in sets["strict"]),
    )
    return merged, sets["strict"]


def evaluate(root, arms, seeds, name, out, *, prefix=None, samples=4):
    if (
        len(arms) != 2
        or arms[0] != "v1"
        or arms[1] not in MODELS
        or not seeds
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError("Expected a baseline, a known alternative and distinct study seeds")
    r = release("validation")
    parents = cohort(r, name)
    studies = {
        (arm, s): check_study(r, root / arm / f"s{s}", name, s, parents, samples=samples)
        for arm in arms
        for s in seeds
    }
    if any(
        studies["v1", s]["checkpoint_sha256"] != JOINT_SHA or "conditioning" in studies["v1", s]
        for s in seeds
    ):
        raise ValueError("Expected shipped v1 control")
    var, control, model = MODELS[arms[1]]
    expected = JOINT_SHA if model is None else sha(ROOT / "models" / model)
    for seed in seeds:
        method = studies[arms[1], seed]
        settings = method["conditioning"]
        if (
            settings["variant"] != var
            or settings["control"] != control
            or method["checkpoint_sha256"] != expected
            or method["tace_sha256"] != studies["v1", seed]["tace_sha256"]
        ):
            raise ValueError("Inconsistent conditioning or force model")
    total = len(parents)
    if prefix is not None:
        if len(seeds) != 1 or not 1 <= prefix <= total:
            raise ValueError("Prefixes require a single seed and a valid count")
        parents = parent_order(seeds[0], parents)[:prefix]
    pairs = r.grouped("pairs") if name != "unsolved" else {}
    rows, pooled, draws_out, groups_out, parents_out, changes = [], [], [], [], [], []
    interruptions = []
    for pid in parents:
        matcher = _Geometries()
        refs = []
        for x in pairs.get(pid, []):
            r.verify_pair(x)
            refs.append(matcher.add(x["daughter"], x["daughter_sha256"]))
        info = dict(parent=pid, formula=r.ledger[pid]["formula"], archive_labels=len(refs))
        local = []
        for s in seeds:
            record = dict(**info, seed=s, keys={})
            control = None
            runs = []
            for arm in arms:
                folder = root / arm / f"s{s}" / pid
                run = check_run(r, folder, pid, studies[arm, s])
                runs.append(run)
                if control is None:
                    control = run[0]
                else:
                    assert_matched(run[0], control)
                    if arm == "masked" and any(
                        any(new.get(k) != v for k, v in old.items())
                        for old, new in zip(control, run[0], strict=True)
                    ):
                        raise ValueError("Null comparison requires bitwise identical starts")
                meta = dict(**info, seed=s, arm=arm)
                metrics, keys, qual = summarize_arm(folder, run, meta, matcher, refs, draws_out, groups_out)
                if (folder / "interruption.json").is_file():
                    interruptions.append(
                        dict(
                            **meta,
                            event=load(folder / "interruption.json"),
                            additional_calls=metrics["calls"] - metrics["nominal_calls"],
                            additional_atoms=metrics["atom_calls"] - metrics["nominal_atom_calls"],
                        )
                    )
                record[arm] = metrics
                record["keys"][arm] = dict(strict=keys, qualified=qual)
                parents_out.append(dict(**meta, **metrics))
            changes.extend(draw_transitions(runs, dict(**info, seed=s), matcher))
            record["overlap"] = overlap(*(record["keys"][a]["strict"] for a in arms), matcher)
            local.append(record)
        rows.extend(local)
        combined, keys = dict(**info), {}
        for arm in arms:
            combined[arm], keys[arm] = pooled_arm(local, arm, matcher, refs)
        combined["overlap"] = overlap(*(keys[a] for a in arms), matcher)
        pooled.append(combined)
    summary = dict(
        cohort=name,
        seeds=seeds,
        samples=samples,
        methods=arms,
        cohort_size=total,
        evaluated_parents=len(parents),
        prefix=prefix,
        data=r.identity,
        checkpoints={a: studies[a, seeds[0]]["checkpoint_sha256"] for a in arms},
        per_seed={s: paired_report([x for x in rows if x["seed"] == s], arms) for s in seeds},
        all_budgets=paired_report(rows, arms),
        pooled_discovery=paired_report(pooled, arms, pooled=True),
        transitions=transitions_summary(changes),
    )
    if name == "labeled" and any(x["archive_labels"] > 1 for x in rows):
        summary["multiple"] = {
            s: paired_report([x for x in rows if x["seed"] == s and x["archive_labels"] > 1], arms)
            for s in seeds
        }
    save(out / "comparison.json", summary)
    save(out / "paired.json", rows)
    save(out / "pooled.json", pooled)
    if interruptions:
        save(out / "interruptions.json", interruptions)
    write_csv(out / "transitions.csv", changes)
    for name, data in [("attempts", draws_out), ("representatives", groups_out), ("parents", parents_out)]:
        write_csv(out / f"{name}.csv", data)
    print(out, summary["all_budgets"]["paired"]["strict"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", choices=["labeled", "unsolved"], default="labeled")
    p.add_argument("--root", type=Path, default=Path("results/labeled"))
    p.add_argument("--arm", choices=list(MODELS), default="pes")
    p.add_argument("--seeds", type=int, nargs="+", default=[29])
    p.add_argument("--samples", type=int, choices=(1, 4), default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", type=int, help="Explicitly restrict one seed to a fixed SHA-ordered prefix")
    args = p.parse_args()
    evaluate(
        args.root,
        ["v1", args.arm],
        args.seeds,
        args.cohort,
        args.out,
        prefix=args.prefix,
        samples=args.samples,
    )
