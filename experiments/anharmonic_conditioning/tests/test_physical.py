import hashlib
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from pusher.artifacts import load, save

from anharmonic import physical
from anharmonic.cost import interruption


class ResumeTest(unittest.TestCase):
    def test_external_interruption_keeps_measured_prefix(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(interruption(folder), (0.0, 0.0, None))
            trace = b'{"stage":"relax","draw":1,"seconds":1.5}\n'
            event = dict(
                stage="relax",
                trace_bytes=len(trace),
                trace_sha256=hashlib.sha256(trace).hexdigest(),
                trace_records=1,
                draw=1,
                calls_on_draw=1,
                last_call_mtime_ns=3_000_000_000,
                inputs_mtime_ns=1_000_000_000,
            )
            save(folder / "interruption.json", event)
            # A successful restart appends measurements to the original trace.
            path = folder / "calls.jsonl"
            path.write_bytes(trace * 4)
            self.assertEqual(interruption(folder), (2.0, 0.0, None))
            path.write_bytes(trace.replace(b"1.5", b"1.4"))
            with self.assertRaises(ValueError):
                interruption(folder)

    def test_signed_force_attempt_must_have_two_meter_counts(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            trace = (
                b'{"stage":"fc3","draw":2,"seconds":0.3,"sites":6}\n'
                b'{"stage":"fc3","draw":2,"seconds":0.4,"sites":162}\n'
            )
            event = dict(
                stage="fc3",
                draw=2,
                sites=162,
                trace_sha256=hashlib.sha256(trace).hexdigest(),
                trace_bytes=len(trace),
                trace_records=2,
                calls_on_draw=2,
                calls_charged=3,
                signed_forces_saved=1,
                last_call_mtime_ns=2_000_000_000,
                stage_start_mtime_ns=1_000_000_000,
            )
            (folder / "calls.jsonl").write_bytes(trace)
            save(folder / "interruption.json", event)
            self.assertEqual(interruption(folder), (0.0, 1.0, event))
            for key in ("calls_charged", "signed_forces_saved", "sites"):
                save(folder / "interruption.json", dict(event, **{key: 0}))
                with self.assertRaises(ValueError):
                    interruption(folder)

    def test_interrupted_stage_still_timed(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(physical.time, "monotonic", side_effect=[3.0, 6.0, 20.0, 21.0]),
        ):
            folder = Path(tmp)
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                with physical.time_phase(folder, "fc_seconds", dict(fc_seconds=0.0)):
                    raise torch.cuda.OutOfMemoryError
            timer = load(folder / "stage-time.json")
            self.assertEqual(timer["fc_seconds"], 3.0)
            with physical.time_phase(folder, "fc_seconds", timer):
                pass
            self.assertEqual(load(folder / "stage-time.json")["fc_seconds"], 4.0)

    def test_defer_once_with_identical_folder(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / pid for pid in ["a", "b"]]
            tried = []

            def stage(path, calc, runtime):
                tried.append(path)
                if len(tried) == 1:
                    raise torch.cuda.OutOfMemoryError
                save(path / "gpu.json", {})

            args = SimpleNamespace(
                device="cpu", paired=False, workers=1, studies=[], ids=None, cpu_only=False
            )
            stub = MagicMock()
            with (
                patch.object(physical, "study_folders", return_value=paths),
                patch.object(physical, "Session", return_value=stub),
                patch.object(physical, "prestage", side_effect=stage),
                patch.object(physical, "ProcessPoolExecutor") as pool,
                patch.object(physical.torch.cuda, "empty_cache"),
                redirect_stdout(io.StringIO()),
            ):
                physical.evaluate(args)
                self.assertEqual(tried, [*paths, paths[0]])
                self.assertEqual(pool.return_value.__enter__.return_value.submit.call_count, 2)
                stub.calc.reset.assert_called_once()
