"""Command-level checks use the frozen screen and local spring calculator, no network or GPU."""

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.io import read

from pusher import Config, generate, weights
from pusher.artifacts import load, save, sha
from pusher.cli import main, parser_for_cli
from pusher.runtime import Session
from pusher.structures import write_cif
from pusher_selector.sample import read_mode_catalog
from tests.test_reduction import PARENT, Springs, batch, draw_for

ROOT = Path(__file__).resolve().parents[1]


def invoke(*command, code=0):
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            main(list(map(str, command)))
        except SystemExit as exc:
            actual = exc.code
        else:
            actual = 0
    if actual != code:
        raise AssertionError(f"Exit {actual}, expected {code}\n{stderr.getvalue()}\n{stdout.getvalue()}")
    return stdout.getvalue(), stderr.getvalue()


class CLITests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run_dir = self.root / "calculation"
        self.enterContext(chdir(self.root))
        self.enterContext(
            patch.dict(os.environ, {"PUSHER_CACHE_DIR": str(self.root / "cache"), "PUSHER_OFFLINE": "0"})
        )
        os.environ.pop("TACE_CHECKPOINT", None)

    def test_one_argument_and_devices(self):
        parser = parser_for_cli()
        for path in ("parent.cif", "POSCAR"):
            opts = parser.parse_args(["generate", path])
            self.assertIsNone(opts.out)
            self.assertEqual(opts.device, "auto")
            self.assertEqual(opts.samples, 4)
            self.assertEqual(opts.generator, "lowk")
        self.assertEqual(parser.parse_args(["generate", "x", "--gpu", "3"]).device, "cuda:3")
        self.assertTrue(parser.parse_args(["--non-interactive", "resume", "x"]).plain)
        invoke("generate", "x", "--gpu", "-2", code=2)
        invoke("generate", "x", "--gpu", "1", "--device", "cpu", code=2)
        with patch("torch.cuda.device_count", return_value=1):
            err = invoke("generate", PARENT, "--gpu", "1", code=1)[1]
            self.assertIn("1 visible", err)

    def test_help_and_doctor_without_science_dependencies(self):
        for args in (["--help"], ["--version"], ["doctor", "--json", "--device", "cpu"]):
            cmd = [sys.executable, "-S", "-m", "pusher", *args]
            p = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
            self.assertNotIn("Traceback", p.stderr)
            if "doctor" in args:
                self.assertEqual(p.returncode, 1)
                self.assertFalse(json.loads(p.stdout)["ok"])
            else:
                self.assertEqual(p.returncode, 0)
                self.assertIn("1.4.0", p.stdout)

    def test_errors_are_actionable_and_do_not_write_outputs(self):
        bad = Path("bad.cif")
        bad.write_text("not a crystal")
        for args, message in [
            (["generate", "missing.cif"], "not found"),
            (["generate", bad], "ordered, periodic CIF or POSCAR"),
            (["generate", ROOT / "examples/POSCAR", "--device", "cpu"], "requires CUDA"),
            (["generate", PARENT, "--samples", "0"], "positive"),
            (["resume", "missing"], "No run plan"),
            (["summary", "missing"], "not a Pusher run"),
            (["evaluate", "missing"], "No sampling receipt"),
            (["verify", "missing"], "No completed report"),
        ]:
            error = invoke(*args, code=1)[1]
            self.assertIn(message, error)
            self.assertNotIn("Traceback", error)
        self.assertFalse(Path("results").exists())
        self.assertFalse(Path("missing").exists())

    def test_offline_check_and_no_model_for_sampling(self):
        with patch("pusher.weights.urlopen", side_effect=AssertionError):
            for expected in ("results/mp-1256", "results/mp-1256-2"):
                stdout, stderr = invoke("sample", PARENT, "--device", "cpu", "--offline", "--json")
                self.assertEqual(json.loads(stdout)["run"], expected)
                self.assertEqual(stderr, "")
                self.assertTrue(Path(expected, "proposals/draw-001.cif").is_file())
                self.assertEqual(json.loads(invoke("summary", expected, "--json")[0])["proposed"], 4)
            status = json.loads(invoke("doctor", "--offline", "--device", "cpu", "--json", code=1)[0])
            self.assertFalse(status["ok"])
            self.assertIn("--download", status["checks"][-1]["detail"])

    def test_budget_is_visible_and_reused_across_commands(self):
        args = ("sample", PARENT, "--device", "cpu", "--offline", "--out", self.run_dir, "--plain")
        with patch("pusher.memory.host_available", return_value=4 << 30) as probe:
            stdout, _ = invoke(*args, "--max-sites", "auto", "--max-force-sites", 3072)
            self.assertIn("Site cap 48", stdout)
            probe.assert_called_once()
        with patch("pusher.memory.snapshot", side_effect=AssertionError("unexpected replanning")):
            budget = json.loads(invoke("summary", self.run_dir, "--json")[0])["supercell_budget"]
            self.assertEqual(budget["max_sites"], 48)
            self.assertEqual(budget["resources"], load(self.run_dir / "resources.json"))
            self.assertEqual(load(self.run_dir / "plan.json")["max_sites"], "auto")
        second = self.root / "fixed"
        invoke("sample", PARENT, "--device", "cpu", "--out", second, "--max-sites", 48, "--offline")
        self.assertEqual(load(second / "draws.json")["draws"], load(self.run_dir / "draws.json")["draws"])

    def test_noninteractive_batch_isolates_errors_and_resumes(self):
        a, b = self.root / "a/seed", self.root / "b/seed"
        shutil.copytree(PARENT, a)
        stdout, stderr = invoke(
            "batch",
            b,
            a,
            "--max-sites",
            1,
            "--device",
            "cpu",
            "--offline",
            "--non-interactive",
            "--no-plots",
            "-o",
            self.run_dir,
            code=1,
        )
        for text in (stdout, stderr):
            self.assertNotIn("\x1b", text)
            self.assertNotIn("\r", text)
        self.assertIn("elapsed", stdout)
        self.assertIn("failed", stdout)
        self.assertIn("complete", stdout)
        ok = self.run_dir / "002-seed"
        stamp = (ok / "summary.csv").stat().st_mtime_ns
        self.assertFalse((ok / "phonons").exists())
        shutil.copytree(PARENT, b)
        invoke("resume", self.run_dir, "--quiet", "--no-plots")
        self.assertEqual((ok / "summary.csv").stat().st_mtime_ns, stamp)
        result = json.loads(invoke("summary", self.run_dir, "--json")[0])
        self.assertEqual([p["state"] for p in result["parents"]], ["complete", "complete"])
        self.assertEqual([p["max_sites"] for p in result["parents"]], [1, 1])
        self.assertEqual([p["max_index"] for p in result["parents"]], [0, 0])
        with (self.run_dir / "summary.csv").open() as f:
            self.assertEqual([r["run"] for r in csv.DictReader(f)], ["001-seed", "002-seed"])

    def test_interrupted_sampling_restores_seed_and_rejects_changed_receipt(self):
        config = Config(device="cpu", parent_id="mp-1256", threads=1, seed=17, max_sites=1)
        with patch("pusher.pipeline.sample", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                generate(PARENT, self.run_dir, config=config)
        plan = sha(self.run_dir / "plan.json")
        result = json.loads(invoke("resume", self.run_dir, "--json", "--offline")[0])
        self.assertEqual(sha(self.run_dir / "plan.json"), plan)
        self.assertEqual(result["counts"]["strict"], 0)
        self.assertIn("site budget", result["reason"].lower())
        self.assertTrue((self.run_dir / "phonons/parent.png").is_file())
        save(self.run_dir / "draws.json", {})
        self.assertIn("changed after sampling", invoke("resume", self.run_dir, code=1)[1])

    def test_partial_screen_import_recovers_from_batch_source(self):
        with patch("pusher.pipeline.sample", side_effect=KeyboardInterrupt):
            invoke("batch", PARENT, "--device", "cpu", "--max-sites", 1, "-o", self.run_dir, code=130)
        child = self.run_dir / "001-mp-1256"
        spectrum = child / "parent/spectrum.npz"
        spectrum.unlink()
        self.assertIn("same --out", invoke("resume", child, code=1)[1])
        invoke("resume", self.run_dir, "--no-plots", "--offline")
        self.assertEqual(sha(spectrum), sha(PARENT / "spectrum.npz"))
        self.assertTrue((child / "report.json").is_file())

    def test_batch_repairs_missing_exports_without_a_session(self):
        invoke("batch", PARENT, "--device", "cpu", "--max-sites", 1, "--no-plots", "-o", self.run_dir)
        path = self.run_dir / "001-mp-1256/parent/parent.cif"
        original = sha(path)
        path.unlink()
        with patch("pusher.jobs._session", side_effect=AssertionError):
            invoke("resume", self.run_dir, "--no-plots", "--offline")
        self.assertEqual(sha(path), original)

    def test_export_validation_and_repair(self):
        draw = draw_for(Atoms("Al", cell=3 * np.eye(3), pbc=True).repeat((2, 1, 1)))
        with (
            patch("pusher.pipeline.sample", return_value=([draw], None)),
            patch.object(Session, "calc", new=Springs()),
            patch("pusher.disjoint.forward", batch),
            patch("pusher_selector.sample.read_mode_catalog", wraps=read_mode_catalog) as catalog,
            patch("pusher.pipeline.write_cif", wraps=write_cif) as generated,
            patch("pusher.structures.write_cif", wraps=write_cif) as exported,
        ):
            invoke("generate", PARENT, "--device", "cpu", "--samples", 1, "-o", self.run_dir)
        catalog.assert_called_once()
        written = [c.args[0] for c in generated.call_args_list + exported.call_args_list]
        self.assertEqual(len(written), len(set(written)))
        out = self.run_dir
        cif = out / "stable/daughter-001.cif"
        poscar = cif.with_suffix(".POSCAR")
        plot = "phonons/draw-001.png"
        original = sha(cif)
        cif.write_text("damaged")
        poscar.unlink()
        (out / plot).write_text("damaged")
        (out / "summary.csv").write_text("damaged")
        error = invoke("verify", out, code=1)[1]
        for name in (cif.name, poscar.name, plot, "summary.csv"):
            self.assertIn(name, error)
        summary = out / "evaluation/summary.json"
        digest = sha(summary)
        summary.unlink()
        with patch("pusher.pipeline.Session", side_effect=AssertionError):
            invoke("resume", out, "--no-plots")
        self.assertEqual(sha(summary), digest)
        self.assertEqual(sha(cif), original)
        self.assertTrue(poscar.is_file())
        self.assertNotIn(plot, load(out / "manifest.json")["sha256"])
        checked = json.loads(invoke("verify", out, "--json")[0])
        self.assertIsNone(checked["rows"][1]["phonons"])
        inputs = out / "evaluation/inputs.json"
        record = load(inputs)
        record["runtime"]["threads"] += 1
        save(inputs, record)
        self.assertIn("inputs.json changed", invoke("verify", out, code=1)[1])
        self.assertIn("inputs.json changed", invoke("resume", out, code=1)[1])

    def test_reduced_cell_export_and_idempotent_cpu_resume(self):
        a = Atoms("Al", cell=3 * np.eye(3), pbc=True).repeat((2, 1, 1))
        draw = draw_for(a)
        with patch("pusher.pipeline.sample", return_value=([draw], None)):
            invoke("sample", PARENT, "--samples", 1, "--out", self.run_dir, "--device", "cpu")
        with patch.object(Session, "calc", new=Springs()), patch("pusher.disjoint.forward", batch):
            output, log = invoke("resume", self.run_dir, "--device", "cpu", "--plain")
        for value in ("Space group", "Atoms", "meV/atom", "THz", "Stable", "1 strict daughter"):
            self.assertIn(value, output)
        self.assertNotIn("\x1b", log + output)
        row = json.loads(invoke("summary", self.run_dir, "--json")[0])["rows"][1]
        self.assertEqual((row["original_atoms"], row["atoms"]), (2, 1))
        self.assertEqual(row["space_group_number"], 221)
        self.assertEqual(row["stability"], "stable")
        self.assertAlmostEqual(row["delta_mev_atom"], -5.0)
        self.assertGreaterEqual(row["min_frequency_thz"], 0)
        for ext in ("cif", "poscar"):
            self.assertEqual(len(read(self.run_dir / row[ext])), 1)
        png = self.run_dir / row["phonons"]
        self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        with (self.run_dir / "summary.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f))[1]["poscar"], row["poscar"])
        manifest = load(self.run_dir / "manifest.json")
        for rel, digest in manifest["sha256"].items():
            self.assertEqual(sha(self.run_dir / rel), digest)
        png.unlink()
        with patch("pusher.runtime.calculator", side_effect=AssertionError):
            invoke("resume", self.run_dir, "--device", "cpu", "--offline")
            self.assertTrue(png.is_file())
            self.assertIn("replay passed", invoke("verify", self.run_dir)[1])
        report = self.run_dir / "report.json"
        save(report, dict(load(report), counts={"strict": 18}))
        self.assertIn("changed since export", invoke("summary", self.run_dir, code=1)[1])
        self.assertIn("disagrees", invoke("resume", self.run_dir, code=1)[1])

    def test_atomic_weight_cache_and_overrides(self):
        data = b"test payload"
        digest = hashlib.sha256(data).hexdigest()
        cache = weights.cache_path()
        with patch("pusher.weights.TACE_SHA256", digest), patch("pusher.weights.urlopen") as url:
            url.return_value = io.BytesIO(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                weights.ensure()
            self.assertFalse(cache.exists())
            self.assertEqual(list(cache.parent.glob("tmp*")), [])
            url.return_value = io.BytesIO(data)
            self.assertEqual(weights.ensure(), cache)
            self.assertEqual(weights.ensure(download=False), cache)
            self.assertEqual(url.call_count, 2)
            other = self.root / "other.pt"
            other.write_bytes(data)
            os.environ["TACE_CHECKPOINT"] = str(other)
            self.assertEqual(weights.ensure(), other)
            self.assertEqual(weights.ensure(cache), cache)
            with self.assertRaises(FileNotFoundError):
                weights.ensure(self.root / "absent.pt")
            cache.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                weights.ensure(cache)
            self.assertEqual(cache.read_bytes(), b"corrupt")
            self.assertEqual(url.call_count, 2)
