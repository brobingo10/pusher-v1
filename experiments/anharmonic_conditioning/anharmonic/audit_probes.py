"""Compare native force gradients and sign conventions with fixed train-only scans."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from pusher.artifacts import save
from pusher.runtime import native_backend
from pusher_model.anharmonic import force_response, signed_forces
from pusher_model.inference import flow_numerics
from pusher_model.joint_flow import coordinates
from pusher_model.saddle_modes import prepare_mode_cell, read_mode_catalog
from pusher_model.tace_encoder import TACEEncoder
from pusher_selector.dataset import checked_json

from .data import TACE, release
from .probes import displacements, evaluate_forces, prepare_query, responses


def audit(encoder, n, device):
    r = release("train")
    values, seen = [], set()
    for row in r.rows("probes"):
        pid = row["parent_id"]
        if row["kind"] != "axis" or pid in seen:
            continue
        if not re.fullmatch("data/" + re.escape(pid) + r"/path-\d+", row["path"]):
            raise ValueError("Probe path mismatch")
        folder = r.folder(pid)
        path = folder / Path(row["path"]).name
        info = checked_json(path / "direction.json", row["direction_sha256"])
        if sum(m["folded_real_rank"] for m in info["selection"]["modes"]) != 1:
            continue
        parent = checked_json(folder / "parent.json", row["condition_sha256"])
        catalog = read_mode_catalog(
            folder / row["spectrum"], parent["geometry"], expected_sha256=row["spectrum_sha256"]
        )
        cell = prepare_mode_cell(parent, catalog, mode_indices=row["mode_ids"], max_sites=48)
        if cell.selection != info["selection"]:
            raise ValueError("Archived mapping mismatch")
        obs = checked_json(path / "probes.json", row["probes_sha256"])["samples"]
        count = len(cell.root_masses)
        coord = coordinates(cell, torch.zeros(count, 64))
        query = prepare_query(cell, coord)
        a, fp, fm = signed_forces(obs, count)
        if not np.isclose(a, query.radius[0]):
            continue
        v = np.array(info["unit_rms_field"])
        sign = np.sign((v * query.field[0]).sum())
        np.testing.assert_allclose(v, sign * query.field[0], atol=2.0e-6, rtol=1.0e-6)
        k = -info["harmonic_curvature_ev_a2"] / count
        f0 = obs[0]["projected_force_ev_a"] / count
        f = np.stack(evaluate_forces(encoder, displacements(cell, query), device))
        live = (f * v).sum(-1).mean(-1)[:: int(sign)]
        out = responses(query, f)
        archived = force_response(*torch.tensor([a, k, f0, fp, fm], dtype=torch.float64))
        adj = out["pes_features"][0, :2].numpy().copy()
        adj[0] *= np.sign((out["pes_axis"] * out["pes_even"]).sum().item()) * sign
        values.append(
            dict(
                parent=pid,
                sites=count,
                radius=a,
                sign=int(sign),
                stiffness_delta=float(abs(k - query.stiffness[0])),
                max_projected_force_delta=float(abs(live - [fp, fm]).max()),
                max_response_delta=float(abs(adj - archived.numpy()).max()),
            )
        )
        seen.add(pid)
        if len(values) == n:
            break
    if len(values) != n:
        raise ValueError("Insufficient records")
    summary = {
        key: np.percentile([v[key] for v in values], [50, 95, 100]).tolist()
        for key in values[0]
        if "delta" in key
    }
    return dict(
        split=r.split,
        subset="first distinct rank-one training parents with matched axis radii",
        quantiles=[50, 95, 100],
        summary=summary,
        rows=values,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports/probe-audit.json"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--count", default=32, type=int)
    args = p.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    with native_backend(), flow_numerics(device):
        encoder = TACEEncoder(TACE).to(device).eval()
        encoder.model.reset_target_property(["energy"])
        result = audit(encoder, args.count, device)
        save(args.out, result)
        print(result["summary"])
