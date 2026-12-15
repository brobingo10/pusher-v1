import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from anharmonic.analysis import COSTS, correspondence
from anharmonic.catalog import index, repeat_audits, write_zip
from anharmonic.discovery import incremental, summarize
from anharmonic.review import verify_manifest


class CatalogTest(unittest.TestCase):
    def test_repeat_signs_and_first_compatible_group(self):
        matcher = SimpleNamespace(same=lambda a, b: abs(a - b) <= 1)
        entries = [
            dict(geometry_sha256=key, offgrid_min_thz=f, seed=i, rep=0)
            for i, (key, f) in enumerate([(0, 0.02), (2, 0.03), (1, -0.01), (2, 0.003)])
        ]
        summary = repeat_audits([0, 2], entries, matcher)
        self.assertEqual(summary[0]["nonnegative_observations"], 1)
        self.assertEqual(summary[0]["worst_audit_thz"], -0.01)
        self.assertEqual(summary[2]["occurrences"], "s1-draw0 s3-draw0")

    def test_indices_and_archive(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "entries.csv"
            header = "parent,seed,arm,rep\n"
            row = "p,29,v1,1\n"
            path.write_text(header + row)
            self.assertIn(("p", 29, "v1", 1), index(path, "rep"))
            path.write_text(header + row * 2)
            with self.assertRaises(ValueError):
                index(path, "rep")
            archive = folder / "data.zip"
            blobs = {"b": b"structure", "a": b"metadata"}
            write_zip(archive, blobs)
            version = archive.read_bytes()
            write_zip(archive, dict(reversed(list(blobs.items()))))
            self.assertEqual(version, archive.read_bytes())
            with ZipFile(archive) as z:
                verify_manifest(z)
                for line in z.read("SHA256SUMS").decode().splitlines():
                    digest, item = line.split()
                    self.assertEqual(hashlib.sha256(z.read(item)).hexdigest(), digest)
            with ZipFile(archive, "a") as z:
                z.writestr("untracked", b"extra")
            with ZipFile(archive) as z, self.assertRaises(ValueError):
                verify_manifest(z)

    def test_matched_structure_indices(self):
        matcher = SimpleNamespace(same=lambda a, b: abs(a - b) <= 1)
        self.assertEqual(correspondence([0, 2], [3, -1, 9], matcher), [(0, 1), (1, 0)])
        self.assertEqual(correspondence([0, 2], [8, 9], matcher), [])
        self.assertEqual(correspondence([], [8], matcher), [])
        # Two distinct candidates may both match a single prior reference.
        self.assertEqual(incremental([1], [0, 2], matcher)["added"], 0)
        self.assertEqual(incremental([1], [0, 3], matcher)["added"], 1)
        self.assertTrue(incremental([], [1], matcher)["newly_solved"])
        with self.assertRaises(ValueError):
            incremental([0, 1], [], matcher)

    def test_additional_work_includes_redundant_budgets(self):
        matcher = SimpleNamespace(same=lambda a, b: a == b)
        rows = []
        for seed in (0, 1):
            row = dict(formula="A", parent="p", first=seed, second=1 - seed)
            for arm, second in (("v1", [seed]), ("pes", [2])):
                row[arm] = {**incremental([0], second, matcher), **{k: 4 for k in COSTS}}
            rows.append(row)
        stats = summarize(rows, ["v1", "pes"])
        self.assertEqual(stats["paired"]["added"]["delta"], 0.5)
        self.assertEqual(stats["per_added"]["calls"]["baseline"], 8)
        self.assertEqual(stats["per_added"]["calls"]["conditioned"], 4)
        self.assertEqual(stats["paired"]["covered"]["delta"], 0)
