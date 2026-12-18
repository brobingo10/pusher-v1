"""Check that the benchmark counts decisions separately from stable structures."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.cell_benchmark import workload
from experiments.cell_report import compare, membership, summarize
from pusher.artifacts import save


def label(i, strict):
    return dict(
        label="strict" if strict else "tolerance_only",
        decision="qualified",
        strict=strict,
        minima_thz=[0.01 if strict else -0.01] * 4,
        geometry_sha256=str(i),
        archived=True,
        force_seconds=10,
        verify_seconds=5,
    )


def policy(*clusters):
    return dict(
        seconds=0.5,
        groups=[dict(rep=c[0], members=c, geometry_sha256=str(c[0])) for c in clusters],
    )


class BenchmarkTests(unittest.TestCase):
    def test_no_inherited_credit_or_multiple_credit(self):
        # Draws 0 and 1 are strict duplicates. Draw 2 loses strict credit when
        # cheap draw 3 is used to represent that group.
        raw = {i: label(i, i < 3) for i in range(4)}
        p = dict(
            attempts=[
                dict(sites=n, verification_sites=n, steps=1, reduction_reason="no_smaller_cell")
                for n in (2, 2, 4, 2)
            ],
            policies=dict(
                original=policy([0, 1], [2, 3]),
                reduction=policy([0], [1], [2], [3]),
                physical=policy([0, 1], [3, 2]),
            ),
        )
        work = workload(p, "original")
        archive = dict(
            groups=2,
            strict=2,
            calls=work["nominal_calls"],
            atoms=work["nominal_atom_evaluations"],
            phonon_atoms=work["phonon_atoms"],
            phonon_calls=work["phonon_calls"],
            relax_seconds=2,
            phonon_seconds=20,
            verify_cpu_elapsed=10,
        )
        with TemporaryDirectory() as d:
            out = Path(d)
            for i in raw:
                save(out / "p" / str(i) / "reduction-time.json", 0.25)
            costs, draws, errors = compare("p", p, raw, raw, archive, out)
        self.assertEqual(costs["original"]["distinct_strict"], 2)
        self.assertEqual(costs["reduction"]["strict_groups"], 3)
        self.assertEqual(costs["reduction"]["distinct_strict"], 2)
        self.assertEqual(costs["physical"]["missed_vs_original"], 1)
        self.assertEqual(costs["physical"]["missing_ids"], [3])
        self.assertEqual(draws[2]["physical_label"], "tolerance_only")
        self.assertEqual(errors["audit_to_physical"]["lost_strict"], 1)
        self.assertEqual(errors["audit_to_physical"]["decision"], 0)
        self.assertEqual(errors["original_to_physical"]["strict"], 2)
        self.assertEqual(summarize([costs["physical"]])["seconds_per_distinct_strict"], 33.5)

    def test_ambiguous_assignment_is_invalid(self):
        with self.assertRaises(ValueError):
            membership(policy([0, 1], [1, 2])["groups"])


if __name__ == "__main__":
    unittest.main()
