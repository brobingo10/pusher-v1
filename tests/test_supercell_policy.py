"""Contract tests for the selector. No release or calculator is needed."""
import gzip
import json
import unittest
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pusher_model.saddle_modes import catalog_from_arrays, generation_matrix
from pusher_selector.catalog import THZ, _matrices, supplemental, with_thirds
from experiments.controls import supplement
from pusher_selector.dataset import Release, _partition
from pusher_selector.features import describe
from pusher_selector.fit import Group, binary, examples, predict
from experiments.controls import supported
from pusher_selector.observations import CACHE_FORMAT, Family, _encode, fold, read
from experiments.controls import Translations, bottleneck, subgroup
from pusher_selector.policy import Policy, load_model
from pusher_selector.projection import periodic, periodic_spectrum
from pusher_selector.replay import logged
from pusher_selector.schedule import budget_choice, schedule
from pusher_selector.space import IDENTITY, Space, index, intersect
from pusher_selector.train import SAMPLING

WEIGHTS = Path(__file__).resolve().parents[1] / "pusher_model/weights/pusher-selector.json"


def synthetic():
    coords = np.array([[0., 0., 0.], [.25, 0., .25]])
    lattice = np.diag([5., 4., 3.])
    masses = np.array([23., 35.5])
    geometry = dict(species=["Na", "Cl"], fractional_coordinates=coords.tolist(),
                    lattice_columns_angstrom=lattice.tolist())
    q = np.array([[0., 0., 0.], [.5, .5, 0.], [.5, 0., 0.],
                  [.25, .5, .75], [.125, .125, .375], [0., 0., .5]])
    freq = np.array([[-3., -3., -2., 0., 0., 0.]] +
                    [[-5.+i*.3, -1.7+i*.01, 1., 2., 3., 4.] for i in range(5)])
    a, b = np.sqrt(masses / masses.sum())
    basis = np.kron(np.array([[b, a], [-a, b]]), np.eye(3))
    v = np.repeat(np.exp(-2j*np.pi*(q @ coords.T)), 3, axis=1)[:, :, None]*basis
    arrays = dict(mesh_0_grid=[8]*3, mode_q_fractional=q, mode_frequencies_thz=freq,
                  mode_eigenvectors=v, graph_to_primitive_site=[0, 1], primitive_atomic_numbers=[11, 17],
                  primitive_masses_amu=masses, primitive_fractional=coords, primitive_lattice_rows_angstrom=lattice)
    graph = dict(center=[0, 0, 0], neighbor=[0, 0, 0], image=[[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
                 phi_eV_per_angstrom2=np.array([-2., 1., 1.])[:, None, None]*np.eye(3),
                 already_multiplicity_weighted=True, masses_amu=masses)
    parent = dict(geometry=geometry, ifc_graph=graph, q=None, generation_matrix=np.eye(3).tolist())
    return parent, catalog_from_arrays(geometry, arrays)


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model(WEIGHTS)

    def setUp(self):
        self.parent, self.base = synthetic()
        self.cat = with_thirds(self.parent, self.base, 12)
        self.space = Space.from_catalog(self.cat)

    def test_translation_bottleneck(self):
        # Two rows compete for a single close neighbour. Independent nearest
        # neighbours in either direction would incorrectly report zero.
        d = np.array([[0., 2., 1.], [0., 3., 4.], [2., 0., 0.]])
        self.assertEqual(bottleneck(d), 1.)
        # The order-four cyclic subgroup has two nonzero shifts up to inversion.
        self.assertEqual(len(subgroup(np.diag([1, 0, 0]), 4)), 2)

    def test_translation_compatibility(self):
        parent = dict(species=["Na"], lattice_columns_angstrom=(4*np.eye(3)).tolist())
        h = np.diag([2, 1, 1])
        g = dict(species=["Na", "Na"], lattice_columns_angstrom=(4*h).tolist(),
                 fractional_coordinates=[[0., 0., 0.], [.5, .025, 0.]])
        check = Translations(parent, g, h)
        identity = np.eye(3, dtype=int)
        self.assertEqual(check.error(h, [identity]), 0.)
        self.assertAlmostEqual(check.error(identity, [identity]), .1)
        other = np.diag([1, 2, 1])
        self.assertAlmostEqual(check.error(other, [identity]), .1)
        self.assertEqual(check.error(other, [identity, identity[[1, 0, 2]]]), 0.)
        # The translated points coincide exactly after swapping unlike species.
        # Such a permutation is not a symmetry of the decorated point set.
        g.update(species=["Na", "Na", "Cl", "Cl"],
                 fractional_coordinates=[[0., 0., 0.], [0., .5, 0.], [.5, 0., 0.], [.5, .5, 0.]])
        parent.update(species=["Na", "Cl"])
        self.assertAlmostEqual(Translations(parent, g, h).error(identity, [identity]), 4.)

    def test_fourier_interpolation(self):
        points = np.array([[1/3, 0., 0.], [1/6, .5, 0.]])
        matrices = _matrices(self.parent, points)
        np.testing.assert_allclose(matrices[:, 0, 0], np.array([-3., -1.])/23.)
        extra = supplemental(self.parent, 6, [3])
        self.assertTrue(extra.modes)
        for m in extra.modes:
            self.assertAlmostEqual(m.frequency_thz, -THZ*np.sqrt(3./23.), places=8)
            self.assertEqual(m.eigenvectors.shape[1], 3)
        self.assertEqual(self.cat.coverage["primary_modes"], len(self.base.modes))
        # A nontrivial basis phase changes the off-diagonal dynamical block.
        g = self.parent["ifc_graph"]
        g.update(center=[0, 1], neighbor=[1, 0], image=[[1, 0, 0], [-1, 0, 0]],
                 phi_eV_per_angstrom2=np.array([np.eye(3), np.eye(3)]))
        val = _matrices(self.parent, points)[:, 0, 3]
        expected = np.exp(2j*np.pi*1.25*points[:, 0])/np.sqrt(23.*35.5)
        np.testing.assert_allclose(val, expected, atol=1.e-12)
        self.assertIs(with_thirds(self.parent, self.base, 4), self.base)
        with self.assertRaises(ValueError):
            with_thirds(self.parent, self.cat, 12)

    def test_cell_frontier_agrees_with_exhaustive_enumeration(self):
        # Keep two different eigenspaces at one q, plus unrelated order 2, 3, 4 and 8 characters.
        take = list(range(len(self.base.modes))) + [len(self.base.modes), len(self.cat.modes)-1]
        cat = replace(self.cat, modes=tuple(self.cat.modes[i] for i in take))
        space = Space.from_catalog(cat)
        for cap in (4, 12, 24, 48):
            expected = set()
            every = set()
            for k in (1, 2, 3):
                for ids in combinations(range(len(take)), k):
                    try:
                        h = tuple(generation_matrix(cat, ids, max_sites=cap).flat)
                    except ValueError as e:
                        self.assertIn("site budget", str(e))
                        continue
                    expected.add(h)
                    every.add((h, ids))
                    self.assertEqual(space.key(reversed(ids)), h)
            cells = list(space.cells(cap))
            self.assertEqual(len(cells), len(expected))
            self.assertEqual({h for h, _ in cells}, expected)
            law = Policy(self.model, space, max_sites=cap, complete=True)
            all_choices = list(law.distribution())
            self.assertEqual({(d.key, d.ids) for d in all_choices}, every)
            self.assertAlmostEqual(sum(d.probability for d in all_choices), 1.)
            for h, folded in cells:
                self.assertEqual(folded, space.folded(h))
                self.assertEqual(space.key(folded), h)
                for ids in space.subsets(h, folded):
                    self.assertEqual(space.key(ids), h)
                    self.assertTrue(1 <= len(ids) <= 3)
                    self.assertLessEqual(space.n*index(h), cap)
        self.assertEqual(intersect(IDENTITY, (1, 1, 0, 4)), intersect(IDENTITY, (-1, -1, 0, 4)))

    def test_normalized_joint_and_conditional_probabilities(self):
        p = Policy(self.model, self.space, max_sites=12)
        history = p.sample(4, 23)
        self.assertEqual(history, p.sample(4, 23))
        self.assertNotEqual(history, p.sample(4, 29))
        for j, chosen in enumerate(history):
            table = list(p.distribution(history[:j]))
            self.assertAlmostEqual(sum(d.probability for d in table), 1., places=12)
            self.assertEqual(len(table), len({(d.key, d.ids) for d in table}))
            self.assertTrue(all(d.probability > 0 for d in table))
            self.assertIn(chosen, table)
        q = Policy(self.model, self.space, max_sites=12, folded=True)
        actual = q.sample(4, 23)
        self.assertEqual([d.key for d in history], [d.key for d in actual])
        self.assertEqual([d.cell_probability for d in history], [d.probability for d in actual])
        self.assertTrue(all(d.ids == self.space.folded(d.key) for d in actual))
        self.assertFalse(np.allclose(p.cell_probabilities(), p.cell_probabilities(history[:1])))
        independent = Policy(self.model, self.space, max_sites=12, diversity=0)
        np.testing.assert_array_equal(independent.cell_probabilities(), independent.cell_probabilities(history))

    def test_schedule_reproduces_cell_and_preserves_default(self):
        for folded in (True, False):
            options = dict(seed=19, max_sites=12, folded=folded)
            plan = schedule(self.model, self.parent, self.base, count=6, strategy="portfolio", **options)
            self.assertEqual(schedule(self.model, self.parent, self.base, count=6, **options).draws, plan.draws)
            self.assertEqual(len(plan.draws), 6)
            base = schedule(self.model, self.parent, self.base, strategy="deterministic", **options)
            self.assertEqual(base.draws[0], plan.draws[0])
            self.assertTrue(plan.draws[0].default)
            for d in plan.draws:
                cell = plan.cell(self.parent, d)
                self.assertLessEqual(len(cell.root_masses), 12)
                for m in cell.selection["modes"]:
                    q = np.array(m["q_parent_fractional"])
                    projected = q @ cell.selection["generation_matrix"]
                    np.testing.assert_allclose(projected, np.rint(projected), atol=1.e-10)
            single = schedule(self.model, self.parent, self.base, count=1, strategy="portfolio", **options)
            self.assertFalse(single.draws[0].default)

    def test_rule_only_schedules_do_not_require_weights(self):
        from pusher_selector.sample import load_selector
        from pusher_selector.schedule import RULES

        for strategy in RULES:
            self.assertEqual(load_selector(strategy), (None, None))
            opts = dict(strategy=strategy, max_sites=12, count=4, seed=29)
            rules = schedule(None, self.parent, self.base, **opts)
            archived = schedule(self.model, self.parent, self.base, **opts)
            self.assertEqual(rules.draws, archived.draws)

    def test_empty_primary_uses_parent_ifcs_and_respects_cap(self):
        empty = replace(self.base, modes=(), branches=(), source_q=())
        for folded in (False, True):
            options = dict(strategy="deterministic", count=1, folded=folded)
            with self.assertRaisesRegex(ValueError, "No unstable"):
                schedule(None, self.parent, empty, max_sites=4, **options)
            plan = schedule(None, self.parent, empty, max_sites=6, **options)
            cell = plan.cell(self.parent, plan.draws[0])
            self.assertEqual(len(cell.root_masses), 6)
            self.assertTrue(all(m["q_denominator"] == 3 for m in cell.selection["modes"]))

    def test_support_and_distance_use_the_full_conditional_distribution(self):
        args = dict(max_sites=12, temperature=1.35, diversity=.6)
        law = Policy(self.model, self.space, **args)
        base = Policy(self.model, self.space, unlearned=True, **args)
        attempted = list(law.distribution())[::7]
        observed = {r.ids for r in attempted}
        cells = {r.key for r in attempted}
        family = Family("parent", "formula", self.space, len(self.base.modes), attempted[0].ids,
                        [], [dict(ids=r.ids) for r in attempted], [])
        result = supported(family, law)
        for name, history in [("initial", []), ("after_default", attempted[:1])]:
            p, q = list(law.distribution(history)), list(base.distribution(history))
            self.assertEqual([r.ids for r in p], [r.ids for r in q])
            self.assertAlmostEqual(result[name]["joint_tv"], .5*sum(abs(x.probability-y.probability)
                                                                    for x, y in zip(p, q, strict=True)))
            self.assertAlmostEqual(result[name]["set"], sum(x.probability for x in p if x.ids in observed))
            self.assertAlmostEqual(result[name]["cell"], sum(x.probability for x in p if x.key in cells))

    def test_no_infeasible_fallback_or_invalid_parameters(self):
        for kw in [dict(max_sites=1), dict(max_sites=4.5), dict(temperature=0), dict(diversity=-1),
                   dict(temperature=float("nan"))]:
            with self.assertRaises(ValueError):
                Policy(self.model, self.space, **kw)
        p = Policy(self.model, self.space, max_sites=4)
        for args in [dict(count=0), dict(count=True), dict(count=1, first=[0, 0]),
                     dict(count=1, first=[len(self.cat.modes)-1])]:
            with self.assertRaises(ValueError):
                p.sample(seed=1, **args)
        empty = replace(self.base, modes=())
        with self.assertRaisesRegex(ValueError, "No unstable"):
            Policy.from_catalog(self.model, empty)

    def test_cell_and_mode_interventions_change_one_component(self):
        opts = dict(seed=29, max_sites=12, count=6)
        portfolio, cells, modes = [schedule(self.model, self.parent, self.base, strategy=name, **opts)
                                   for name in ("portfolio", "cells", "modes")]
        self.assertEqual(portfolio.draws[0], cells.draws[0])
        self.assertEqual(portfolio.draws[0], modes.draws[0])
        for both, varying, fixed in zip(portfolio.draws, cells.draws, modes.draws, strict=True):
            self.assertEqual(both.key, varying.key)
            self.assertEqual(both.cell_probability, varying.cell_probability)
            self.assertEqual(varying.given_cell_probability, 1.)
            self.assertEqual(fixed.cell_probability, 1.)
            self.assertEqual(fixed.key, portfolio.draws[0].key)
            cells.cell(self.parent, varying)
            modes.cell(self.parent, fixed)

    def test_both_work_limits_hold_for_each_parent(self):
        self.assertEqual(budget_choice([10, 2, 2, 2, 2, 2], 4), ("portfolio", 6))
        self.assertEqual(budget_choice([10, 5, 5, 5, 10, 10], 4), ("portfolio", 4))
        # Linear bound satisfied, squared bound violated by the 18-site proposal.
        self.assertEqual(budget_choice([10, 18, 5, 5, 1, 1], 4), ("deterministic", 4))
        with self.assertRaises(ValueError):
            budget_choice([10, 10], 4)
        plan = schedule(self.model, self.parent, self.base, max_sites=12, count=6, reference_draws=4)
        sizes = [index(d.key)*len(self.base.species) for d in plan.draws]
        self.assertLessEqual(sum(sizes), plan.budget["max_total_sites"])
        self.assertLessEqual(sum(n*n for n in sizes), plan.budget["max_total_squared_sites"])
        self.assertIn(len(sizes), (4, 6))

    def test_orthogonal_gauge_and_phase_invariance(self):
        rng = np.random.default_rng(1729)
        modes = []
        for m in self.cat.modes:
            k = m.eigenvectors.shape[1]
            unitary = np.linalg.qr(rng.normal(size=(k, k)) + 1j*rng.normal(size=(k, k)))[0]
            modes.append(replace(m, eigenvectors=m.eigenvectors @ unitary))
        other = Space.from_catalog(replace(self.cat, modes=tuple(modes)))
        for key, ids in self.space.cells(12):
            a, b = [describe(s, key, ids) for s in (self.space, other)]
            np.testing.assert_allclose(a.x, b.x, atol=1.e-12)
            np.testing.assert_allclose(a.blocks, b.blocks, atol=1.e-12)
        a, b = [Policy(self.model, s, max_sites=12) for s in (self.space, other)]
        np.testing.assert_allclose(a.cell_probabilities(), b.cell_probabilities(), atol=1.e-12)

    def test_unrelated_periodic_cells_and_normalization(self):
        target = dict(key=(1, 0, 0, 1, 2, 0, 0, 0, 1), images=[[0, 0, 0], [0, 1, 0]],
                      field=np.array([[1., 0.], [-1., 0.]])/np.sqrt(2))
        profile = periodic_spectrum(target)
        self.assertAlmostEqual(periodic(profile, target["key"]), 1.)
        self.assertAlmostEqual(periodic(profile, IDENTITY), 0.)
        self.assertAlmostEqual(periodic(profile, tuple(np.diag([2, 1, 1]).flat)), 0.)
        self.assertAlmostEqual(periodic(profile, tuple(np.diag([2, 2, 1]).flat)), 1.)

    def test_logged_replay_uses_only_tried_choices_and_counts_unique_basins(self):
        f = Family("x", "test-formula", self.space, len(self.base.modes), (), [],
                   [dict(ids=(0,), stage=0, labels=[1, 0]), dict(ids=(1,), stage=1, labels=[2, 2])],
                   [dict(strict=True), dict(strict=False)])
        out = logged(f, self.model, [SAMPLING], primary_only=True)
        np.testing.assert_allclose(out[0], [15/16, 15/16, 2., 2.])
        out = logged(f, self.model, [dict(control="uniform")])
        np.testing.assert_allclose(out[0], [1-.75**4, 2-.75**4-.5**4, 3., 1.])

    def test_logged_replay_matches_direct_enumeration_when_support_is_complete(self):
        # At 24 sites a doubled cell fits. Two independent halves cannot both fit.
        s = replace(self.space, n=24, waves=((1, 0, 0, 2), (0, 1, 0, 2)),
                    **{k: getattr(self.space, k)[:2] for k in
                       ("depth", "rank", "participation", "effective_mass", "peak")})
        f = Family("x", "formula", s, 2, (), [],
                   [dict(ids=(0,), stage=0, labels=[1, 1]), dict(ids=(1,), stage=0, labels=[2, 2])],
                   [dict(strict=True), dict(strict=False)])
        actual = logged(f, self.model, [SAMPLING, dict(SAMPLING, control="unlearned")])
        for i, unlearned in enumerate((False, True)):
            p = Policy(self.model, s, unlearned=unlearned)

            def expectation(history, policy=p):
                if len(history) == 4:
                    unique = {d.ids for d in history}
                    return np.array([int((0,) in unique), len(unique), 4, sum(d.ids == (0,) for d in history)])
                return sum(d.probability * expectation(history + [d], policy) for d in policy.distribution(history))

            np.testing.assert_allclose(actual[i], expectation([]), atol=1.e-12)

    def test_budget_uses_only_start_sizes_and_demands_equal_prefixes(self):
        def mock(sizes):
            return [{"parent": {"species": ["C"]*n}} for n in sizes]
        key = ("multiple", 29, "p")
        starts = {key: {"portfolio-joint": mock([10, 4, 5, 2]), "deterministic-joint": mock([10]*4),
                        "six-joint": mock([10, 4, 5, 2, 5, 4])}}
        metrics = {key: {method: {"sites": sum(len(d["parent"]["species"]) for d in shots)}
                        for method, shots in starts[key].items()}}
        decisions = supplement(metrics, starts)
        self.assertEqual(decisions[0]["used"], "six-joint")
        self.assertEqual(metrics[key]["budget-joint"], metrics[key]["six-joint"])
        starts[key]["six-joint"][2]["seed"] = 0
        with self.assertRaisesRegex(ValueError, "Starts differ"):
            supplement(metrics, starts)

    def test_outcomes_change_fitted_weights(self):
        x = np.array([[-1.], [1.]])
        estimates = [predict(binary([Group(x, np.array(y))], ["x"], .05, 1.), x)
                     for y in ([0., 1.], [1., 0.])]
        self.assertGreater(*estimates[0][::-1])
        self.assertLess(*estimates[1][::-1])

    def test_stage_exclusion_and_repeated_orientation_weight(self):
        good = dict(ids=(0,), stage=0, labels=[1, 0])
        other = dict(ids=(1,), stage=0, labels=[0, 0])
        follow = dict(ids=(2,), stage=1, labels=[1, 1])
        # A geometry-only label in the observed cell, without usable power supervision.
        target = dict(strict=True, branch="path-00/plus", power=[0.])
        f = Family("parent", "NaCl", self.space, len(self.base.modes), (), [],
                   [good, other], [target])
        f2 = replace(f, pid="polymorph", trials=[good, other, good, follow])
        self.assertEqual(fold(f), fold(f2))
        a, b = (examples(family, primary_only=True) for family in (f, f2))
        for task in ("cell", "modes"):
            self.assertEqual(len(a[task]), len(b[task]))
            for x, y in zip(a[task], b[task], strict=True):
                np.testing.assert_array_equal(x.y, y.y)
                np.testing.assert_array_equal(x.x, y.x)
        self.assertEqual(len(b["cell"]), 1)
        self.assertEqual(len(examples(f2)["cell"]), 2)
        self.assertAlmostEqual(sum(g.weight for g in examples(f2)["cell"]), 1.)

    def test_zero_logit_prior_does_not_reward_extra_options(self):
        zero = {k: 0. for k in self.model["sampling"]}
        p = Policy(dict(self.model, sampling=zero), self.space, max_sites=12, unlearned=True)
        by_index = {}
        for c, mass in zip(p.cells, p.cell_probabilities(), strict=True):
            k = index(c.key)
            by_index[k] = by_index.get(k, 0.) + mass
            choices, q = p.mode_probabilities(c.key)
            by_size = {}
            for ids, prob in zip(choices, q, strict=True):
                by_size[len(ids)] = by_size.get(len(ids), 0.) + prob
            np.testing.assert_allclose(list(by_size.values()), 1./len(by_size))
        self.assertGreater(len(by_index), 1)
        np.testing.assert_allclose(list(by_index.values()), 1./len(by_index))

    def test_conditional_draws_have_stable_prefix_and_preserve_seed(self):
        p = Policy(self.model, self.space, max_sites=12)
        first = tuple(schedule(self.model, self.parent, self.base, strategy="deterministic",
                               max_sites=12).draws[0].ids)
        for anchor in ((), first):
            seq = p.sample(6, 75, first=anchor)
            self.assertEqual(seq[:4], p.sample(4, 75, first=anchor))
            start = int(bool(anchor))
            for j in range(start, len(seq)):
                self.assertIn(seq[j], list(p.distribution(seq[:j])))

    def test_wrong_split_or_corrupted_cache_is_rejected(self):
        f = Family("parent", "NaCl", self.space, len(self.base.modes), (), [], [], [])
        header = json.dumps(dict(format=CACHE_FORMAT, split="train", families=1))
        raw = (header+"\n"+_encode(f)+"\n").encode()
        footer = json.dumps({"sha256": sha256(raw).hexdigest()}).encode()+b"\n"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.gz"
            path.write_bytes(gzip.compress(raw+footer))
            self.assertEqual(read(path, "train")[1][0].pid, "parent")
            with self.assertRaises(ValueError):
                read(path, "validation")
            path.write_bytes(gzip.compress(raw.replace(b"NaCl", b"other")+footer))
            with self.assertRaisesRegex(ValueError, "Modified family cache"):
                read(path, "train")

    def test_split_guard_before_loading_and_index_integrity(self):
        with self.assertRaises(ValueError):
            Release("nonexistent", "test")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trials.jsonl"
            # An undecodable record of the other split is never parsed.
            raw = b'{"split":"train","parent_id":"one"}\n{"split":"test",invalid}\n'
            path.write_bytes(raw)
            digest = sha256(raw).hexdigest()
            self.assertEqual(list(_partition(path, digest, "train")), [json.loads(raw.splitlines()[0])])
            with self.assertRaises(ValueError):
                list(_partition(path, "bad", "train"))
            with self.assertRaises(ValueError):
                list(_partition(path, digest, "test"))


if __name__ == "__main__":
    unittest.main()
