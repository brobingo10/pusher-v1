"""Parent-dependent limits, immutable policy and bounded supplemental spectra."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import numpy as np
import torch

from pusher import Config, generate, memory, resume, verify
from pusher.artifacts import load, save
from pusher.bounded import check_cuda_graph
from pusher.budget import AUTO_POLICY, check_memory, estimate, resolve
from pusher.cli import parser_for_cli
from pusher.force_constants import qpoint_chunk
from pusher.pipeline import _prepare, _receipt
from pusher.runtime import Session
from pusher_model.mode_schedule import folded_modes, select_modes
from pusher_selector.catalog import inference_catalog, supplemental
from pusher_selector.schedule import schedule
from pusher_selector.space import IDENTITY, Space
from tests.test_supercell_policy import synthetic

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class BudgetTests(unittest.TestCase):
    def test_parent_dependence_and_force_limit(self):
        cfg = Config()
        # Without a target GPU the historical request remains available.
        self.assertEqual([cfg.budget(n)["max_sites"] for n in (3, 12, 13, 20, 54)], [48, 48, 52, 80, 216])
        self.assertEqual(Config(max_force_sites=8192).budget(54)["max_index"], 2)
        self.assertEqual(Config(max_force_sites=6144).budget(54)["max_index"], 1)
        self.assertEqual(Config(max_sites=48).budget(54)["max_index"], 0)
        budget = Config(parent_copies=6, max_force_sites=64 * 72 - 1).budget(18)
        self.assertEqual(budget["requested_sites"], 108)
        self.assertEqual(budget["max_sites"], 71)
        self.assertEqual(budget["max_index"], 3)
        self.assertEqual(budget["largest_force_cell_sites"], 54 * 64)
        self.assertEqual(Config(max_sites=192, max_force_sites=12288).budget(32)["max_sites"], 192)
        for arg in ["max_sites", "parent_copies", "max_force_sites"]:
            for bad in (False, -1, 0, 1.5, "infinite"):
                with self.subTest(arg=arg, bad=bad), self.assertRaises(ValueError):
                    Config(**{arg: bad})
        with self.assertRaisesRegex(ValueError, "max-force-sites"):
            Config(max_force_sites=63)

    def test_hardware_capacity_and_explicit_caps(self):
        hw = dict(
            neighbors=44,
            available_vram_bytes=32 << 30,
            available_ram_bytes=16 << 30,
            host_baseline_bytes=memory.HOST_BASE,
        )
        cfg = Config()
        large = cfg.budget(3, resources=hw)
        self.assertGreater(large["max_sites"], 128)
        self.assertEqual(large["limiting_factor"], "VRAM")
        self.assertLessEqual(large["reserved_vram_bytes"], 32 * 2**30 * cfg.vram_fraction)
        self.assertEqual(cfg.budget(54, resources=hw)["max_index"], 2)
        self.assertEqual(Config(parent_copies=4).budget(3, resources=hw)["max_sites"], 48)
        for less in (dict(hw, neighbors=70), dict(hw, available_vram_bytes=12 << 30)):
            self.assertLess(cfg.budget(3, resources=less)["max_sites"], large["max_sites"])
        limited = replace(cfg, vram_fraction=0.5)
        self.assertLess(limited.budget(3, resources=hw)["max_sites"], large["max_sites"])
        tight = dict(hw, available_ram_bytes=100 << 20)
        self.assertEqual(cfg.budget(3, resources=tight)["max_index"], 0)
        self.assertEqual(Config(max_sites=48).budget(3, resources=tight)["max_sites"], 48)
        with self.assertRaisesRegex(MemoryError, "RAM"):
            check_memory(48, tight, 0.85)
        with self.assertRaisesRegex(MemoryError, "VRAM"):
            check_memory(108, hw, 0.25)
        for x in (0, -1, 1.01, True, float("nan")):
            with self.assertRaises(ValueError):
                Config(vram_fraction=x)

    def test_cgroup_headroom_is_respected(self):
        with TemporaryDirectory() as tmp:
            group = Path(tmp)
            for name, value in [("current", 100), ("max", 1000), ("high", 200)]:
                (group / f"memory.{name}").write_text(str(value))
            with patch("pusher.memory._cgroups", return_value=(group,)):
                self.assertEqual(memory.host_available(), 100)
                (group / "memory.high").write_text("max")
                self.assertEqual(memory.host_available(), 900)

    def test_graph_and_checkpoint_boundaries(self):
        parent = load(EXAMPLES / "mp-1256" / "parent.json")
        self.assertEqual(memory.neighbors(parent), 44)
        hw = dict(
            neighbors=44, available_vram_bytes=12 << 30, available_ram_bytes=16 << 30, host_baseline_bytes=0
        )
        # 48 sites fit after checkpointing but a smaller cell before the switch does not.
        self.assertLess(estimate(48, 44)["reserved_vram_bytes"], 12 << 30)
        budget = Config(vram_fraction=1).budget(1, resources=hw)
        self.assertLess(budget["max_sites"], 48)
        for i in range(1, budget["max_sites"] + 1):
            check_memory(i, hw, 1)
        with self.assertRaises(MemoryError):
            check_memory(budget["max_sites"] + 1, hw, 1)

    def test_cli_and_historical_validation(self):
        parser = parser_for_cli()
        for command in ("batch", "sample", "generate"):
            defaults = parser.parse_args([command, "x"])
            self.assertEqual((defaults.max_sites, defaults.max_force_sites), ("auto", None))
            args = parser.parse_args(
                [command, "x", "--max-sites", "auto", "--parent-copies", "6", "--max-force-sites", "6144"]
            )
            self.assertEqual((args.max_sites, args.parent_copies, args.max_force_sites), ("auto", 6, 6144))
            args = parser.parse_args([command, "x", "--max-sites", "48", "--vram-fraction", ".7"])
            self.assertEqual((args.max_sites, args.vram_fraction), (48, 0.7))
        self.assertEqual(parser.parse_args(["validate", "--snapshot", "x", "--out", "y"]).max_sites, 48)

    def test_automatic_search_checks_only_whole_parent_multiples(self):
        hw = dict(neighbors=44, available_ram_bytes=16 << 30, host_baseline_bytes=memory.HOST_BASE)
        for n, gib in [(16, 8), (48, 14)]:
            resources = dict(hw, available_vram_bytes=gib << 30)
            check_memory(n, resources, 0.85)
            self.assertGreaterEqual(Config().budget(n, resources=resources)["max_index"], 1)
            old = resolve(n, "auto", resources=resources, policy=None)
            self.assertEqual(old["max_index"], 0)

        # Compare the closed form to explicit per-cell checks around both switches.
        for degree in (15, 44, 75, 135):
            for gib in (1, 8, 12, 14, 24, 32):
                resources = dict(hw, neighbors=degree, available_vram_bytes=gib << 30)
                for n in (1, 3, 16, 48, 54):
                    budget = Config().budget(n, resources=resources)
                    for i in range(1, budget["max_index"] + 1):
                        check_memory(i * n, resources, 0.85)
                    with self.assertRaises(MemoryError):
                        check_memory((budget["max_index"] + 1) * n, resources, 0.85)

    def test_original_auto_plan_reuses_its_recorded_planner(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = Config(device="cpu", max_force_sites=128)
            with (
                patch("pusher.pipeline.sample", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                generate(EXAMPLES / "mp-1256", out, config=cfg)
            plan = load(out / "plan.json")
            self.assertEqual(plan.pop("budget_policy"), AUTO_POLICY)
            save(out / "plan.json", plan)
            with patch("pusher.memory.capacity", wraps=memory.capacity) as capacity:
                self.assertEqual(resume(out), verify(out))
            self.assertTrue(capacity.called)
            self.assertTrue(all(c.kwargs["parent_sites"] is None for c in capacity.call_args_list))
            self.assertEqual(load(out / "plan.json"), plan)

    def test_raw_screen_guard_precedes_model_load(self):
        session = Session(Config(device="cpu", max_force_sites=191))
        with TemporaryDirectory() as tmp, patch.object(Session, "calc", new_callable=PropertyMock) as calc:
            with self.assertRaisesRegex(ValueError, "192-site force"):
                _prepare(EXAMPLES / "POSCAR", Path(tmp), session)
            calc.assert_not_called()

    def test_policy_bound_before_sampling_and_restored_for_resume(self):
        cfg = Config(device="cpu", max_force_sites=128, parent_copies=20, vram_fraction=0.6)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (
                patch("pusher.pipeline.sample", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                generate(EXAMPLES / "mp-1256", out, config=cfg)
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                generate(EXAMPLES / "mp-1256", out, config=replace(cfg, parent_copies=21))
            with patch("pusher.memory.snapshot", side_effect=AssertionError):
                report = resume(out)
            self.assertEqual(
                report["supercell_budget"], cfg.budget(3, resources=load(out / "resources.json"))
            )
            self.assertIn("site budget", report["reason"].lower())
            self.assertEqual(verify(out), report)
            batch = load(out / "draws.json")
            batch["supercell_budget"]["max_sites"] += 1
            save(out / "draws.json", batch)
            save(out / "receipt.json", _receipt(out))
            with self.assertRaisesRegex(ValueError, "supercell budget"):
                verify(out)

    def test_old_numeric_plan_can_finish(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = Config(device="cpu", max_sites=1)
            with (
                patch("pusher.pipeline.sample", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                generate(EXAMPLES / "mp-1256", out, config=cfg)
            plan = load(out / "plan.json")
            plan["pusher"] = "1.3.0"
            for k in ("parent_copies", "max_force_sites", "vram_fraction"):
                del plan[k]
            save(out / "plan.json", plan)
            self.assertEqual(resume(out), verify(out))
            self.assertEqual(plan, load(out / "plan.json"))

    def test_large_mode_and_folding(self):
        parent, cat = synthetic()
        wave = replace(cat.modes[0], q=np.array([1 / 25, 0.0, 0.0]), mesh_grid=np.full(3, 25))
        cat = replace(cat, modes=(wave,), branches=cat.branches[:1], source_q=cat.source_q[:1])
        self.assertEqual(select_modes(cat, 48), [])
        self.assertEqual(folded_modes(cat, [0], 50), [0])
        plan = schedule(None, parent, cat, count=1, strategy="deterministic", max_sites=50)
        self.assertEqual(len(plan.cell(parent, plan.draws[0]).root_masses), 50)

    def test_dense_q_batches_shrink_for_large_cells(self):
        self.assertEqual(qpoint_chunk(3), 256)
        for sites in (54, 96, 108, 200):
            count = qpoint_chunk(3 * sites, 512)
            self.assertGreaterEqual(count, 1)
            self.assertLessEqual(count * 16 * (3 * sites) ** 2, 16 << 20)
        self.assertEqual(qpoint_chunk(3000), 1)

    def test_fallback_uses_requested_period_and_stops(self):
        parent, cat = synthetic()
        empty = replace(cat, modes=(), branches=(), source_q=())
        with (
            patch("pusher_selector.catalog.with_thirds", return_value=empty),
            patch(
                "pusher_selector.catalog.supplemental",
                side_effect=lambda p, k, orders, **kw: cat if k == 25 else None,
            ) as search,
        ):
            self.assertIs(inference_catalog(parent, empty, 48), empty)
            self.assertEqual(search.call_args.args[1], 24)
            result = inference_catalog(parent, empty, 64)
            self.assertEqual(result.coverage["supplemental_orders"], [25])
            self.assertEqual(search.call_args.args[1], 25)

    def test_chunked_spectra_and_support_guards(self):
        parent, _ = synthetic()
        reference = supplemental(parent, 6, [3, 6])
        with patch("pusher_selector.catalog.BATCH_BYTES", 8192):
            small = supplemental(parent, 6, [3, 6])
        self.assertEqual(small.branches, reference.branches)
        np.testing.assert_allclose(
            [m.frequency_thz for m in small.modes], [m.frequency_thz for m in reference.modes]
        )
        with patch("pusher_selector.catalog.CATALOG_BYTES", 1), self.assertRaisesRegex(ValueError, "memory"):
            supplemental(parent, 6, [3, 6])
        with self.assertRaisesRegex(ValueError, "memory"):
            Space.from_catalog(reference).subsets(IDENTITY, range(300), complete=True)

    def test_cuda_preflight_includes_reusable_cache(self):
        batch = SimpleNamespace(
            num_nodes=3400, edge_index=SimpleNamespace(device=torch.device("cuda"), shape=(2, 150_000))
        )
        with (
            patch("torch.cuda.mem_get_info", return_value=(2**30, 32 * 2**30)),
            patch("torch.cuda.memory_allocated", return_value=2**30),
            patch("torch.cuda.memory_reserved", return_value=2**30),
        ):
            with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "150,000 edges"):
                check_cuda_graph(batch, 115_000)
            with patch("torch.cuda.memory_reserved", return_value=20 * 2**30):
                check_cuda_graph(batch, 115_000)
