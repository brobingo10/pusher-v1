"""Turn 07 into observed Portfolio choices. No old outcome is a training target.

Power is a regression on the mapped displacement, even for a shortcut.  Choice
labels need an actual one-hop action. Do not use the augmented training basis
as a record of what the search tried. Keep one observation per measured job.
"""

import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pusher.artifacts import bind, sha
from pusher_model.daughter_physics import geometry_sha256 as tag
from pusher_model.saddle_modes import read_mode_catalog
from pusher_selector.catalog import inference_catalog
from pusher_selector.dataset import checked_json
from pusher_selector.features import describe, overlap, selection_features
from pusher_selector.observations import _target
from pusher_selector.space import Space

from .dataset import _partition

MANIFEST = "2d164618017e296506676ba8e36548230b5ff3d746f425793b503f906017b60b"
SNAPSHOT = "d555a692e64e14af"


def table(path, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def _direct_routes(routes, attempts, parents, rejects):
    """Retain one-hop launches, including only transfers from their actual fixed endpoint."""
    candidates = defaultdict(list)
    for r in routes:
        a = attempts[r["job_id"]]
        if not (
            a["roots"] == [r["root_id"]]
            and a["formula_key"] == r["formula_key"] == parents[r["root_id"]]["formula_key"]
        ):
            raise ValueError("Route and launch disagree on root or composition")
        if not (a["phase"] == r["phase"] and r["arrival"] == a["path"]):
            raise ValueError("Route and launch disagree on phase or endpoint")
        if r["hops"] != 1:
            rejects["shortcut_not_action"] += 1
            continue
        if r["phase"] == "transfer":
            # The variable stage must start at this very fixed endpoint.
            if r["fixed_relaxation"] != a["source"]:
                rejects["unlaunched_transfer_alias"] += 1
                continue
            if not (r["fixed_geometry_sha256"] == a["input_sha256"]):
                raise ValueError("Transfer geometry differs from the input")
        else:
            if not (r["phase"] == "expand01" and a["origin"] == "restart"):
                raise ValueError("Expected a direct restart")
            if not (r["fixed_relaxation"] == a["original_seed"]["relaxation"]):
                raise ValueError("Restart source differs from the recorded relaxation")
            if not (a["original_seed"]["start_sha256"] == a["input_sha256"]):
                raise ValueError("Restart input digest mismatch")
        candidates[r["job_id"]].append(r)
    if not (set(candidates) == set(attempts)):
        raise ValueError("Every measured attempt must have a direct launch record")
    return candidates


def _outcome(job, route, attempt, representatives, checked):
    """Verify a measurement against its training representative before labeling it."""
    endpoint = attempt.get("representative")
    if not endpoint:
        if attempt["status"] not in ("nonconverged", "not_lower"):
            raise ValueError(f"Missing representative for job {job}")
        return attempt["status"], False
    ref = representatives[endpoint]
    if not (ref["formula_key"] == route["formula_key"] and ref["split"] == "train"):
        raise ValueError(f"Representative for job {job} crosses the split or composition")
    decision = checked(ref["proof"]["verified"])
    if not (
        (decision["decision"], decision["strict"], decision["minima_thz"], decision["tag"])
        == (ref["decision"], ref["strict"], ref["minima_thz"], ref["geometry_sha256"])
    ):
        raise ValueError(f"Phonon receipt differs from the representative for job {job}")
    if not (
        ref["strict"] == (ref["qualified"] and len(ref["minima_thz"]) == 4 and min(ref["minima_thz"]) >= 0)
    ):
        raise ValueError(f"Strict flag disagrees with the four minima for job {job}")
    if not (ref["stress_gpa"] <= 0.01 and ref["fmax_ev_a"] <= 0.0005):
        raise ValueError(f"Force or stress exceeds the convergence tolerance for job {job}")
    if ref["strict"]:
        replay = checked(ref["proof"]["replay"])
        if not (replay["full_grid"] and replay["max_delta_thz"] < 2e-5):
            raise ValueError(f"Strict endpoint failed full replay for job {job}")
    if route["status"] == "candidate":
        if not (route["measured_endpoint"] == endpoint and route["decision"] == ref["decision"]):
            raise ValueError(f"Measured endpoint or decision mismatch for job {job}")
    return ("strict" if ref["strict"] else ref["decision"]), ref["strict"]


def _actions(candidates, attempts, parents, representatives, checked, pending, rejects):
    inventory = []
    for job, rs in candidates.items():
        # Historical copies of the same route are not distinct attempts.
        if not (
            len({(r["ancestor_id"], r["fixed_relaxation"]["path"], r["directions"][0]["sha256"]) for r in rs})
            == 1
        ):
            raise ValueError(f"Conflicting direct records for job {job}")
        r = min(rs, key=lambda x: (x["view"]["representation"] != "native", x["route"]))
        rejects["repeated_direct_record"] += len(rs) - 1
        a = attempts[job]
        if not (a["status"] == r["arrival_status"]):
            raise ValueError(f"Arrival status changed for job {job}")
        if not (r["root_id"] in parents and len(r["directions"]) == 1):
            raise ValueError(f"Expected one direction from a training parent for job {job}")
        status, hit = _outcome(job, r, a, representatives, checked)
        v = r["view"]
        root = r["root_id"]
        pid = r["ancestor_id"]
        info = dict(
            job=job,
            pid=pid,
            root=root,
            phase=a["phase"],
            formula=r["formula_key"],
            route=r["route"],
            outcome=status,
            hit=int(hit),
            endpoint=a.get("representative"),
            method=r["method"],
            role="root" if pid == root else "intermediate",
        )
        inventory.append(info)
        if r["status"] == "unaligned":
            info["exclude"] = "unmapped"
            continue
        if r["method"] == "legacy_gamma":
            info["exclude"] = "legacy_gamma"
            continue
        if pid != root and (v["representation"] != "native" or v["selection"]["parent_mesh_grid"] != [8] * 3):
            info["exclude"] = "intermediate_without_native_8grid"
            continue
        meta = checked(r["directions"][0])
        if "selection" not in meta:
            raise ValueError(f"Missing mode selection for job {job}")
        sel = meta["selection"]
        if not (len(sel["source_site"]) == a["n"]):
            raise ValueError(f"Generation site count mismatch for job {job}")
        pending[pid]["actions"].append(
            dict(
                info=info,
                view=v,
                ancestor_sha=r["ancestor_sha256"],
                selection=sel,
                base_sha=tag(meta["generation_parent"]),
            )
        )
    return inventory


def _power_targets(pairs, parents, pending):
    power = []
    for r in pairs:
        root = r["root_id"]
        if not (r["strict"] and r["formula_key"] == parents[root]["formula_key"]):
            raise ValueError(f"Expected a strict training target with the same composition for {root}")
        info = dict(
            pid=r["parent_id"],
            root=root,
            route=r["route"],
            formula=r["formula_key"],
            phase=r["phase"],
            hops=r["hops"],
            endpoint=r["measured_endpoint"],
        )
        power.append(info)
        if r["representation"] != "native":
            info["exclude"] = "non_native"
            continue
        if r["parent_id"] != root and r["selection"]["parent_mesh_grid"] != [8] * 3:
            info["exclude"] = "intermediate_without_native_8grid"
            continue
        pending[r["parent_id"]]["power"].append(dict(info=info, view=r, ancestor_sha=r["ancestor_sha256"]))
    if not (len(power) == 855):
        raise ValueError("Expected 855 default training pairs")
    return power


def _parent_inputs(root_dir, parents, pending):
    todo = []
    for pid, obs in sorted(pending.items()):
        items = obs["actions"] + obs["power"]
        if not (len({(r["info"]["root"], r["ancestor_sha"]) for r in items}) == 1):
            raise ValueError(f"Inconsistent root or ancestor geometry for {pid}")
        root = items[0]["info"]["root"]
        if root == pid:
            p = parents[root]
            if not (items[0]["ancestor_sha"] == p["geometry_sha256"]):
                raise ValueError(f"Root geometry digest mismatch for {pid}")
            files = (root_dir / "data" / pid, p["condition_sha256"], "spectrum.npz", p["spectrum_sha256"])
        else:
            v = items[0]["view"]
            if not (v["parent_dir"].startswith("conditions/train/") and pid == v["parent_id"]):
                raise ValueError(f"Invalid intermediate training parent {pid}")
            files = (
                root_dir / v["parent_dir"],
                v["condition_sha256"],
                v["spectrum"],
                v["spectrum_sha256"],
            )
        todo.append((pid, files, obs))
    return todo


def jobs(release):
    """Join executed actions to their sealed measurements using the train partition only."""
    if (
        release.split != "train"
        or release.identity["manifest_sha256"] != MANIFEST
        or release.identity["snapshot"] != SNAPSHOT
    ):
        raise ValueError(f"Expected the training partition of release {SNAPSHOT}")

    def by_split(name):
        return _partition(release.directory / name, release.hashes[name], "train")

    def checked(ref):
        path = (release.root / ref["path"]).resolve(strict=True)
        if not path.is_relative_to(release.root):
            raise ValueError("Source outside the release workspace")
        return checked_json(path, ref["sha256"])

    parents = {r["root_id"]: r for r in by_split("parents.jsonl")}
    attempts = {r["job_id"]: r for r in by_split("attempts.jsonl")}
    representatives = {r["path"]: r for r in by_split("representatives.jsonl")}
    if not (len(attempts) == 2014 and len(representatives) == 1822):
        raise ValueError("Expected 2,014 measured launches and 1,822 representatives on train")
    rejects = Counter()
    candidates = _direct_routes(by_split("routes.jsonl"), attempts, parents, rejects)
    pending = defaultdict(lambda: dict(actions=[], power=[]))
    inventory = _actions(candidates, attempts, parents, representatives, checked, pending, rejects)
    power = _power_targets(by_split("train/pairs.jsonl"), parents, pending)
    return _parent_inputs(release.root, parents, pending), inventory, power, rejects


def family(args):
    pid, (folder, pc, filename, fs), obs = args
    parent = checked_json(folder / "parent.json", pc)
    primary = read_mode_catalog(folder / filename, parent["geometry"], expected_sha256=fs)
    cat = inference_catalog(parent, primary, 48)
    entries = obs["actions"] + obs["power"]
    if not (tag(parent["geometry"]) == entries[0]["ancestor_sha"]):
        raise ValueError(f"Parent geometry differs from the catalog record for {pid}")
    if not cat.modes:
        return None, [(p["info"], "no_catalog") for p in entries]
    space = Space.from_catalog(cat)
    lookup = {(wave, b): i for i, (wave, b) in enumerate(zip(space.waves, cat.branches, strict=True))}
    cells = {}
    actions, targets, excluded = [], [], []
    for p in entries:
        event = "selection" in p
        info = p["info"]
        sel = p["selection"] if event else p["view"]["selection"]
        ids = []
        for m in sel["modes"]:
            k = ((*m["q_numerator"], m["q_denominator"]), tuple(m["branch_indices"]))
            if k not in lookup:
                break
            j = lookup[k]
            if abs(space.depth[j] + m["frequency_thz"]) > 5e-6 or space.rank[j] != m["folded_real_rank"]:
                break
            ids.append(j)
        if not ids or len(ids) != len(sel["modes"]):
            excluded.append((info, "outside_catalog"))
            continue
        if not (len(set(ids)) == len(ids)):
            raise ValueError(f"Repeated mode indices for {pid}")
        key = space.key(ids)
        if key != tuple(np.ravel(sel["generation_matrix"])):
            excluded.append((info, "not_spanning"))
            continue
        if key not in cells:
            cells[key] = describe(space, key, space.folded(key))
        c = cells[key]
        if event:
            # Validate that the assigned features describe the actual action and cell.
            from pusher_model.saddle_modes import prepare_mode_cell

            cell = prepare_mode_cell(dict(parent, ifc_graph=None), cat, mode_indices=ids, max_sites=48)
            if not (tag(cell.conditioning["geometry"]) == p["base_sha"]):
                raise ValueError(f"Generation cell mismatch for {pid}")
            actions.append(
                dict(
                    **info,
                    cell=list(key),
                    ids=sorted(ids),
                    x=c.x.tolist(),
                    m=selection_features(space, c, [tuple(sorted(ids))])[0].tolist(),
                )
            )
        else:
            if len(c.folded) < 2:
                excluded.append((info, "no_power_choice"))
                continue
            t = _target(p["view"], parent, cat, space, ids)
            y = np.asarray(t["power"])
            if y.sum() <= 1.0e-6:
                excluded.append((info, "no_resolved_power"))
                continue
            targets.append(
                dict(
                    **info,
                    x=c.blocks.tolist(),
                    y=(y / y.sum()).tolist(),
                    strength=min(1.0, float(y.sum() / 0.25)),
                )
            )
    from itertools import combinations

    overlaps = []
    for a, b in combinations([x for x in actions if x["hit"]], 2):
        if a["phase"] != b["phase"]:
            continue
        left, right = sorted([tuple(a["cell"]), tuple(b["cell"])])
        z = overlap(space, cells[left], cells[right])
        overlaps.append(
            dict(
                x=np.asarray(z, dtype=float).tolist(),
                same=int(a["endpoint"] == b["endpoint"]),
                phase=a["phase"],
                left=list(left),
                right=list(right),
                jobs=[a["job"], b["job"]],
            )
        )
    r = entries[0]["info"]
    return dict(
        pid=pid, root=r["root"], formula=r["formula"], actions=actions, power=targets, overlaps=overlaps
    ), excluded


def extract(release, out, workers):
    todo, inventory, power, rejects = jobs(release)
    print(len(todo), "parent catalogs", len(inventory), "launches", len(power), "power candidates", rejects)
    labels = {r["route"]: r for r in power}
    actions = {r["job"]: r for r in inventory}
    families = []
    with ProcessPoolExecutor(workers) as pool:
        for i, (f, excluded) in enumerate(pool.map(family, todo, chunksize=4)):
            if f and (f["actions"] or f["power"]):
                families.append(f)
            for r, reason in excluded:
                x = actions[r["job"]] if "job" in r else labels[r["route"]]
                x["exclude"] = reason
            if i % 200 == 0:
                print("extracted", i, flush=True)
    if not (
        {x["job"] for f in families for x in f["actions"]}
        == {x["job"] for x in inventory if "exclude" not in x}
    ):
        raise ValueError("Registered and extracted actions disagree")
    if not (
        {x["route"] for f in families for x in f["power"]}
        == {x["route"] for x in power if "exclude" not in x}
    ):
        raise ValueError("Registered and extracted power targets disagree")
    table(out / "action_provenance.csv", inventory)
    table(out / "power_provenance.csv", power)
    stats = dict(
        manifest=MANIFEST,
        discarded_routes=dict(rejects),
        families=len(families),
        split="train",
        formulas=len({f["formula"] for f in families}),
        roots=len({f["root"] for f in families}),
        power=dict(Counter(r.get("exclude", "used") for r in power)),
    )
    for phase in ["transfer", "expand01"]:
        subset = [r for r in inventory if r["phase"] == phase]
        keep = [x for x in subset if not x.get("exclude")]
        pairs = [x for f in families for x in f["overlaps"] if x["phase"] == phase]
        stats[phase] = dict(
            jobs=len(subset),
            used=len(keep),
            exclusions=dict(Counter(x["exclude"] for x in subset if x.get("exclude"))),
            outcomes=dict(Counter(x["outcome"] for x in keep)),
            direct_roots=sum(x["role"] == "root" for x in keep),
            root_families=len({x["root"] for x in keep}),
            overlaps=len(pairs),
            same=sum(x["same"] for x in pairs),
        )
    cache = out / "observations.json"
    bind(cache, dict(stats=stats, families=families))
    bind(out / "labels.json", dict(stats, sha256=sha(cache), source_sha=sha(__file__)))
    print(json.dumps(stats, indent=2))
    return families, sha(cache)
