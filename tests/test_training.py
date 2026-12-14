"""Training loss, dataset boundaries and repeatable validation sampling."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np
import torch

from pusher_model.inference import load_snapshot_flow
from pusher_model.mode_schedule import mode_schedule, select_modes
from pusher_model.probe_data import initial_branch, target_radius
from pusher_model.saddle_modes import generation_matrix
from pusher_model.soft_mode_flow import RadialVelocity, projected_stiffness
from pusher_model.tace_encoder import TACE_SHA256
from pusher_model.training_data import _splits, open_snapshot
from experiments.train_cartesian import family_weights, flow_loss, random_streams


def row(parent, branch="plus", split="train"):
    return dict(parent_id=parent, formula=parent, branch=branch, split=split)


class TrainingTests(unittest.TestCase):
    def test_parent_weighting(self):
        rows = [row("a"), row("a", "minus"), row("b")]
        weights = family_weights(rows)
        self.assertEqual(weights["a"] * 2, weights["b"])
        self.assertEqual(sum(weights[r["parent_id"]] for r in rows), len(rows))

    def test_split_leakage_and_duplicates(self):
        validation = row("c", split="validation")
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            _splits([row("a"), row("a", "minus", "validation")])
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            _splits([row("a"), dict(validation, formula="a")])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            _splits([row("a"), row("a"), validation])
        self.assertEqual(len(_splits([row("a"), validation])["test"]), 0)

    def test_snapshot_identity_and_index_integrity(self):
        pairs = "\n".join(map(json.dumps, [row("a"), row("b", split="validation")])).encode()
        meta = dict(format="pusher-tace-v1", physics=dict(checkpoint_sha256=TACE_SHA256),
                    hashes={"pairs.jsonl": sha256(pairs).hexdigest()})
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "releases" / "fixture"
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_text(json.dumps(meta))
            (folder / "pairs.jsonl").write_bytes(pairs)
            archive = Path(name) / "snapshot.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("features.json", json.dumps(dict(snapshot=folder.name)))
                for f in folder.iterdir():
                    z.write(f, "index/" + f.name)
            with open_snapshot(folder) as local, open_snapshot(archive) as portable:
                self.assertEqual(local.identity, portable.identity)
                self.assertEqual(local.splits, portable.splits)
            (folder / "pairs.jsonl").write_bytes(pairs + b"\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"), open_snapshot(folder):
                pass

    def test_linear_path_and_per_crystal_vector_loss(self):
        ctx = SimpleNamespace(graph=SimpleNamespace(node_batch=torch.tensor([0, 1, 1])), site_counts=[1, 2])
        source = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        target = source * 3.
        times = torch.tensor([.25, .75])

        def velocity(context, xt, t):
            torch.testing.assert_close(xt, source * torch.tensor([[1.5], [2.5], [2.5]]))
            return target - source + torch.tensor([[3., 4., 0.], [0., 0., 0.], [2., 0., 0.]])

        losses = flow_loss(SimpleNamespace(velocity=velocity), ctx, source, target, times)
        torch.testing.assert_close(losses, torch.tensor([25., 2.]))

    def test_reproducible_separate_streams(self):
        def draw(epoch):
            rng, gen = random_streams(13, epoch, "cpu")
            return rng.normal(), torch.rand((), generator=gen).item()

        self.assertEqual(draw(0), draw(0))
        self.assertNotEqual(draw(0), draw(1))

    def test_legacy_checkpoint_rejected_before_loading_tace(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            load_snapshot_flow(Path(__file__).resolve().parents[1] / "pusher_model/weights/flow.pt", "unused")

    def test_signed_probe_targets(self):
        radii = [.025, .075, .15, .25]
        curve = -np.square(radii)
        self.assertAlmostEqual(target_radius(radii, curve, .25), .125)
        self.assertAlmostEqual(target_radius(radii, [0., 1., 3., 2.], .65), radii[0])
        self.assertAlmostEqual(target_radius(radii, [-1., -2., -1., 10.], 1.), radii[1])
        self.assertEqual(initial_branch("path-01/from-minus-gamma-plus"), "path-01/minus")
        self.assertEqual(initial_branch("path-04/plus"), "path-04/plus")

    def test_schedule_covers_distinct_cells_under_budget(self):
        qs = [[.5, 0., 0.], [0., .5, 0.], [0., 0., 0.], [0., 0., .125]]
        modes = [SimpleNamespace(q=np.array(q), mesh_grid=np.full(3, 8)) for q in qs]
        catalog = SimpleNamespace(modes=modes, species=("Na", "Cl"))
        draws = mode_schedule(catalog, 4, 8)
        self.assertEqual(tuple(select_modes(catalog, 8)), draws[0])
        self.assertEqual(draws[0], (0, 1, 2))
        self.assertEqual(set(draws[1:]), {(2,), (0,), (1,)})
        for ids in draws:
            self.assertLessEqual(np.linalg.det(generation_matrix(catalog, ids, max_sites=8))*2, 8)
        self.assertEqual(mode_schedule(catalog, count=4, max_sites=2), [(2,)] * 4)

    def test_compressed_stiffness_matches_full_periodic_blocks(self):
        phi = np.array([np.diag([-4., -2., 1.]), np.eye(3), np.eye(3), np.eye(3)])
        graph = dict(center=[0, 0, 1, 0], neighbor=[0, 1, 0, 1], phi_eV_per_angstrom2=phi)
        cell = SimpleNamespace(conditioning={"ifc_graph": graph})
        root = torch.tensor([1., 1., 1., 2., 2., 2.])
        q, _ = torch.linalg.qr(torch.arange(12.).reshape(6, 2))
        compressed = projected_stiffness(cell, (root, q))
        coeff = torch.tensor([.25, -.1])
        disp = ((q @ coeff) / root).reshape(2, 3).numpy()
        expected = -np.einsum("ai,aij,aj->", disp[graph["center"]], phi, disp[graph["neighbor"]])
        self.assertAlmostEqual((coeff @ compressed @ coeff).item(), expected, places=6)

    def test_radial_speed_damps_only_transverse_noise_at_zero_output(self):
        velocity = RadialVelocity()
        for param in velocity.parameters():
            param.data.zero_()
        # One antisymmetric internal mode along x, plus perpendicular noise in y.
        mode = torch.tensor([[1., 0., 0.], [-1., 0., 0.]])
        q = mode.reshape(-1, 1) / np.sqrt(2)
        graph = SimpleNamespace(node_batch=torch.zeros(2, dtype=torch.long), forces=torch.zeros_like(mode))
        ctx = SimpleNamespace(graph=graph, site_counts=[2], mode_factors=[(torch.ones(6), q)], draw_features=None,
                              stiffness=[torch.eye(1)], nodes=torch.zeros(2, 64), pooled=torch.zeros(1, 64),
                              centered=lambda u: u, site_masses=torch.ones(2))
        noise = mode.roll(1, 1) * .01
        speed = velocity(ctx, mode * .05 + noise, torch.tensor([.25]))
        torch.testing.assert_close(speed, -2 * noise, rtol=1.e-6, atol=1.e-7)
        torch.testing.assert_close(velocity(ctx, mode * 0, torch.zeros(1)), mode * 0)
