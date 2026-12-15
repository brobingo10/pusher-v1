"""Sensitivity to physical probe lines inside degenerate validation eigenspaces."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pusher.artifacts import bind, load, save, sha
from pusher.runtime import native_backend
from pusher_model.inference import flow_numerics
from pusher_model.saddle_modes import prepare_mode_cell
from pusher_model.tace_encoder import TACEEncoder

from .cache import archived_cells, load_cache
from .data import TACE, release
from .probes import (
    PES_KEYS,
    SETTINGS,
    displacements,
    evaluate_forces,
    fixed_query,
    prepare_query,
    responses,
)
from .score import load_velocity, score_rows, summary

FIELDS = [78198, 78199, 78200]
CONTROL = SETTINGS["ray_seed"]
PRIMARY = "scaled_vector"
MODEL = Path("models/joint-pes.pt")
FOLDER = Path("reports/coefficients")
BASE = Path("results/orientations")
KEYS = ("amplitude", "signed", "direction", "composition", "rms", "bounded_rms")


def changed_cells(view, state):
    """Visit only scored views containing at least one genuine choice of ray."""
    r = release("validation")
    selected = []
    for i, label in enumerate(state["labels"]):
        ranks = state["tensors"]["groups"][i].sum(-1)
        if (view == "scheduled" or len(label["ids"]) >= 2) and torch.any(ranks > 1):
            selected.append((i, label))
    if view == "archive":
        cells = archived_cells(r, list(r.rows("pairs")), [row for _, row in selected])
        for (i, _), (key, cell) in zip(selected, cells, strict=True):
            yield i, key, cell
    else:
        for i, label in selected:
            pid, ids = label["parent"], label["ids"]
            parent, catalog, _ = r.parent(pid)
            yield i, (pid, tuple(ids)), prepare_mode_cell(parent, catalog, mode_indices=ids, max_sites=48)


def changed(state, view, encoder, seed, cache):
    """Replace only rank > 1 rows, including all of their cross-block responses."""
    t = dict(state["tensors"])
    for k in PES_KEYS:
        t[k] = t[k].clone()
    work = Counter()
    active, measured = [], {}
    for i, key, cell in changed_cells(view, state):
        block = torch.where(t["groups"][i].sum(-1) > 1)[0]
        rec = {k: t[k][i] for k in ("groups", "basis", "dual")}
        base = prepare_query(cell, rec)
        m, k = base.axis.shape
        np.testing.assert_allclose(t["pes_axis"][i, :m, :k], base.axis, atol=2.0e-6)
        active.append(i)
        if key not in measured:
            alternative = prepare_query(cell, rec, ray_seed=seed)
            query = fixed_query(cell, alternative.axis[block.numpy()], alternative.basis)
            path = cache / f"view-{i}.json"
            if not path.exists():
                t0 = time.monotonic()
                f = evaluate_forces(encoder, displacements(cell, query), torch.device("cpu"))
                save(
                    path,
                    dict(
                        axis=query.axis.tolist(),
                        forces=[x.tolist() for x in f],
                        seconds=time.monotonic() - t0,
                    ),
                )
            item = load(path)
            np.testing.assert_allclose(item["axis"], query.axis, atol=1.0e-9)
            measured[key] = responses(query, item["forces"])
            work.update(
                unique_sets=1,
                probes=2 * len(block),
                probe_atoms=2 * len(block) * len(cell.root_masses),
                seconds=item["seconds"],
            )
        data = measured[key]
        for name in PES_KEYS:
            if name in ("pes_mask", "pes_features"):
                t[name][i, block] = data[name]
            else:
                t[name][i, block, :k] = data[name]
    return dict(state, tensors=t), active, dict(work)


def evaluate(encoder, view):
    path = Path(f"results/val-{view}.pt")
    reference = load(FOLDER / f"{view}-s13.json")
    if reference["cache_sha256"] != sha(path) or reference["methods"][PRIMARY] != sha(MODEL):
        raise ValueError("Changed projected comparison")
    state = load_cache(path, "validation", view)
    model = load_velocity(MODEL, PRIMARY, 13, state["data"])
    original = reference["rows"]
    combined = [
        dict(
            {k: r[k] for k in ("parent", "formula", "branch", "ids", "target_l2")},
            metrics={"v1": r["metrics"]["masked"], str(CONTROL): r["metrics"][PRIMARY]},
        )
        for r in original
    ]
    costs = {}
    active = None
    for seed in FIELDS:
        cache = BASE / view / str(seed)
        bind(
            cache / "plan.json",
            dict(view=view, field=seed, data=reference["cache_sha256"], settings=SETTINGS),
        )
        variant, indices, costs[seed] = changed(state, view, encoder, seed, cache)
        marked = [state["labels"][i] for i in indices]
        if active is None:
            active = marked
        if marked != active:
            raise ValueError("Different sets of affected labels")
        rows = score_rows(variant, {PRIMARY: model}, reference["draws"], reference["seed"])
        for out, row in zip(combined, rows, strict=True):
            if any(out[k] != row[k] for k in ("parent", "branch", "ids", "target_l2")):
                raise ValueError("Mismatched sources or labels")
            changed_view = any(all(item[k] == row[k] for k in item) for item in marked)
            out["affected"] = changed_view
            metrics = row["metrics"][PRIMARY]
            out["metrics"][str(seed)] = metrics
            if not changed_view:
                for name, v in metrics.items():
                    if abs(v - out["metrics"][str(CONTROL)][name]) > 5.0e-6:
                        raise ValueError("Control score changed on a rank-one selection")
        if sum(r["affected"] for r in combined) != len(indices):
            raise ValueError("Changed label count")
        print(view, seed, costs[seed], flush=True)

    def stats(rows):
        s = summary(rows, reference="v1")
        return dict(
            parents=s["parents"],
            views=s["views"],
            metrics={v: {k: vals[k] for k in KEYS} for v, vals in s["methods"].items()},
        )

    changed_only = [r for r in combined if r["affected"]]
    output = dict(
        view=view,
        checkpoint_sha256=sha(MODEL),
        cache_sha256=sha(path),
        production_field=CONTROL,
        alternate_fields=FIELDS,
        extra_work=costs,
        full=stats(combined),
        affected=stats(changed_only),
        rows=combined,
    )
    save(FOLDER / f"orientations-{view}.json", output)
    print(
        view,
        [
            (k, v["amplitude"]["conditioned"], v["direction"]["conditioned"])
            for k, v in output["full"]["metrics"].items()
        ],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with native_backend(), flow_numerics(torch.device("cpu")):
        encoder = TACEEncoder(TACE).eval()
        encoder.model.reset_target_property(["energy"])
        for view in ("scheduled", "archive"):
            evaluate(encoder, view)
