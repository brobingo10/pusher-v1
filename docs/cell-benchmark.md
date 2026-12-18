# Cross-supercell matching on the archived LowK proposals

**The proposed policy verified 294 groups and returned 111 distinct strict structures.** Relative to reduction alone it saved 10.8% of total atom evaluations and 7.4% of measured serial time per distinct strict structure. It missed one strict structure that both older policies found. This is a cost–recall tradeoff on these 115 parents.

## Verification workload and yield

| Policy | Groups | Phonon calls | Phonon atom evaluations | Total atom evaluations | Qualified | Strict groups | Distinct strict | Parents with ≥1 | Missed of 113 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original v1.2 | 278 | 71,752 | 92,284,228 | 94,377,642 | 113 | 108 | 108 | 58 | 5 |
| Reduction only | 311 | 74,746 | 95,675,922 | 97,769,978 | 119 | 114 | 112 | 60 | 1 |
| Physical matching | 294 | 68,184 | 85,078,066 | 87,172,122 | 116 | 111 | 111 | 60 | 2 |

The reduction-only increase over v1.2 is 3.68% for phonons and 3.59% including relaxation. Physical matching uses 16 more groups than v1.2 but 7.81% fewer phonon atom evaluations and 7.63% fewer total atom evaluations. It groups 37 sets with different original sizes, including 17 with different **verification** sizes. All 139 pairs it accepts also matched under v1.2. Of 31 additional pairs grouped by v1.2, 13 failed the energy check, seven failed volume agreement and 11 failed the period check.

On the common catalogue the proposed policy returns four strict structures absent from original v1.2 and loses one of its 108. Reduction alone returns the same four additional structures and retains all 108. Its 114 strict groups include two extra credits for the same physical structures. As a sensitivity check, counting all three sets of strict representatives under the original v1.2 partition yields 108, 110 and 109 distinct structures respectively.

## Wall time

The following figures sum measured stage wall times for all 115 parents, with the shared stages charged once to each arm. The [accounting details](#accounting) explain the limits of this serial estimate.

| Policy | Relaxation (s) | Reduction + grouping (s) | Signed forces and baselines (s) | CPU checks (s) | Serial total (s) | s / distinct strict | Post-relaxation s / distinct strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original v1.2 | 510.09 | 1.27 | 12,819.40 | 14,505.95 | 27,836.71 | 257.75 | 253.02 |
| Reduction only | 510.09 | 5.97 | 13,464.14 | 14,975.75 | 28,955.94 | 258.54 | 253.98 |
| Physical matching | 510.09 | 5.99 | 12,125.04 | 13,920.24 | 26,561.35 | 239.29 | 234.70 |

Using each arm's own strict group count instead gives 257.75, 254.00 and 239.29 seconds per strict group. With the common identity rule the proposed time per discovery fell 7.16% versus v1.2 and 7.44% versus reduction alone.

### Direct post-relaxation wall time

All 23 fresh representative calculations on the four-parent timing panel reproduced their benchmark classes. Physical matching finished fastest in total on these four parents. It missed the 14-site result described below, so original v1.2 took less time per discovery on this panel.

| Policy | Groups | Total elapsed seconds | Distinct strict | Seconds per distinct strict |
| --- | ---: | ---: | ---: | ---: |
| Original v1.2 | 6 | 163.13 | 3 | 54.38 |
| Reduction only | 11 | 383.73 | 3 | 127.91 |
| Physical matching | 6 | 141.52 | 2 | 70.76 |

## Stability changes

Each row compares the labels for the same 385 draws. The first three use the individual post-reduction verification as reference. The remaining rows compare labels assigned by the indicated grouping policies. A lost or gained strict label refers to a **draw**, so these counts differ from distinct structures missed.

| From | To | Changed class | Strict flips | Strict to non-strict | Non-strict to strict |
| --- | --- | ---: | ---: | ---: | ---: |
| Individual checks | Original v1.2 | 18 | 6 | 3 | 3 |
| Individual checks | Reduction only | 7 | 2 | 1 | 1 |
| Individual checks | Physical matching | 13 | 4 | 2 | 2 |
| Original v1.2 | Reduction only | 11 | 4 | 2 | 2 |
| Original v1.2 | Physical matching | 15 | 4 | 2 | 2 |
| Reduction only | Physical matching | 6 | 2 | 1 | 1 |

Of 91 skipped draws under physical matching, 51 had a different original site count from their representative. Ten of those 51 changed class and three flipped strict status. Among 40 equal-size draws, three changed class and one flipped strict status. Of the 22 draws whose verification sizes still differed after reduction, six changed class and two flipped strict status. In the 30 direct original-versus-reduced pairs, one real-space conflict became an instability. No strict status changed in those 30 pairs. The maximum replay error for recorded minima was 2.75 × 10⁻¹² THz. The archived ambiguous direct Γ case remained inconclusive, including identical translation diagnostics.

### The two missed strict structures

- **Seven versus 14 sites.** A pair with identical energy per atom and a 0.00146 Å displacement bound passed the structural gates. The cheaper seven-site draw had 3³ force-cell minima of +0.0604 and −0.0444 THz on the two meshes. It failed mesh convergence. The 14-site member passed with four minima of +0.0837, +0.0413, +0.0834 and +0.0418 THz. Both older policies found it.
- **Four sites in every draw.** All three policies chose the same four-site representative. It showed a real-space conflict. Another group member with an aligned displacement bound of only 0.000104 Å passed all four tests. Only the exhaustive audit found this strict endpoint.

**Exploratory retry.** After observing the first miss, we checked what would happen if an inconclusive representative triggered one test of the cheapest member with a larger original site count. This would add two verifications, 292 calls, 216,264 atom evaluations and 51.56 measured seconds. It would recover the 14-site daughter, reaching 112/113. This post hoc check is excluded from the default policy and the tables above. Further evaluation on different parents is needed before using it to predict recall.

## Paired design

The comparison uses the same first 115 of 211 eligible parents as the [archived study](variable-cell/benchmark.md), four LowK draws each at seed 29. The archive ledger SHA-256 is `a5c6a143d4af969d25544caf6b6d814db01478f1913b3336f01d404f0ab6d51a`. It is an exploratory comparison on this partial, single-seed cohort. No proposals were regenerated. The three policies share the expanded references, launch structures, trajectories and full-precision relaxed endpoints. Of 460 starts, 75 did not converge and 385 entered grouping.

- **Original v1.2** uses the unreduced endpoint, the release matcher with implicit primitive and supercell searches, and residual-force ranking. The benchmark requires identical representatives and memberships to the archived plans.
- **Reduction only** uses the [strict primitive check](lowk.md#primitive-cell-verification), compares only equally sized verification cells and ranks by selected sites, original sites, force and draw.
- **Physical matching** uses the same strict reduction and [explicit common-period checks](lowk.md#cross-supercell-matching). It chooses the lowest nominal signed-force cost within each mutually compatible group.

The two reduction arms share all 385 decisions and single-point observations. Of 79 geometrically proposed reductions, 74 passed, four failed force agreement and one failed reconstruction. The other 306 had no smaller proposal. The [selection code](../experiments/cell_benchmark.py) froze representatives, membership and pairwise evidence before comparing phonon outcomes. This run's selection file has SHA-256 `bab052bced2cfe6329537d898364c870aaa021dc2a2be7d96badfdb513745446`, including local timings. Replays check the actual groups and pair metrics independently of elapsed time.

For every candidate the audit checks the selected verification geometry directly, even when all three policies would skip that draw. Only exact geometry and force-cell matches can reuse archived results. The 385 individual decisions use 249 exact matches and 136 fresh TACE-OAM-L force calculations. Another 30 original representatives have both an unreduced and a reduced decision. Thus the audit uses 279 archive records, including one exact match from outside the original representative set. The 44 other accepted reductions have no paired unreduced phonons in this comparison.

Both force cells retain the original relaxed lattice multiplied by 3 and 4, including after a change of basis. Verification uses the original four mesh and force-cell tests and independent Phonopy replay. Strict credit requires qualification and four nonnegative minima. The [report code](../experiments/cell_report.py) checks evidence digests, geometry, matrix, signed-force counts, agreement tests and the original parent totals. Extra wavevector probes are outside this comparison.

## Accounting

A policy's strict group count uses its own definition of identity. To count **distinct** stable structures consistently, map each verified strict representative to its parent and frozen physical group. Give one credit per such group. The audited catalogue is the union of physical groups with a strict individually checked endpoint, including the paired original-cell results. A miss means that the policy returned no verified strict representative for that entry. This comparison depends on the proposed geometric equivalence tolerances. As a sensitivity check, also count coverage of the two older partitions using the same verified representatives.

For **classification disagreements** only, project each policy's representative label to its member draws, then compare on all 385 common candidates. A class is strict, tolerance-only or the unqualified decision. Strict flips compare only the strict boolean. Individual checks of eliminated draws test the representative assumption directly. A disagreement can arise from different finite force lattices even for equivalent local geometries.

**Work** includes one parent reference per draw, optimizer observations and rebuilds, any primitive single points and both sets of signed displacements and baselines. For n displaced sites and N original sites each representative costs 2 + 12n force calls and 2n + 546nN evaluated atoms. Only representatives count toward a policy's verification costs. Audit-only work is excluded.

**Full-cohort time** sums measured active wall seconds per stage. Each policy is charged the archived reference and relaxation share, its reduction and matching times, both force calculations and CPU qualification with independent replay. Identical measurements are charged to each policy using them. These sums estimate serial work, exclude model loading, parent screening, proposal generation, queue waits and optional probes, and do not measure elapsed time of three fresh 115-parent runs. Archive scheduling, prefetch, GPU load and CPU contention can affect these numbers. The denominator is the total number of distinct strict structures across the cohort, including the time spent on unsuccessful parents.

**Direct time** separately runs the post-relaxation evaluation on four parents. They were selected by the four smallest combined nominal workloads among parents whose group counts differ between the two reduction policies. Each policy starts with the same archived trajectories in a clean directory. A synchronized clock covers trajectory checks, reduction if enabled, grouping, fresh signed forces, qualification and direct replay. Model loading and file staging precede the clock. The order rotates by parent. All policies for a given parent run sequentially on the same GPU. This deliberately small workload tests the timing method and cannot estimate the full-cohort speedup.

## Reproduction

Use the project environment with the pinned TACE checkpoint, a fresh output directory and the original Worker 10 archive. The latter supplies `inputs/test/s29`, `runs/test/s29/plans`, `evidence/test` and `reports/s29/prefix_main-grid`. It is a separate local input. The [aggregate results](cell-benchmark.json) can be read without the archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TACE_CHECKPOINT="$PWD/models/TACE-OAM-L.pt"
archive=../10_cell_variable_train
out=results/paired-reproduction
python -m experiments.cell_benchmark prepare "$archive" "$out"
python -m experiments.cell_benchmark select "$archive" "$out"
python -m experiments.cell_benchmark audit "$archive" "$out" --workers 9
OMP_NUM_THREADS=2 python -m experiments.cell_benchmark force "$archive" "$out"
python -m experiments.cell_benchmark verify "$archive" "$out"
OMP_NUM_THREADS=2 python -m experiments.cell_benchmark timed "$archive" "$out"
python -m experiments.cell_benchmark report "$archive" "$out"
```

For parallel runs, start one force process per visible GPU with `CUDA_VISIBLE_DEVICES` set to a single device, then multiple CPU verification processes. Workers lock jobs individually. If overlapping these stages, run verification once more after force collection finishes to pick up any outstanding jobs. For two timing processes use `--workers 2 --shard 0` and `--workers 2 --shard 1` on separate GPUs. The measured run used two RTX 5090s and up to seven concurrent fresh CPU verifications. It computed reduction-only representatives first and then the remaining audit jobs.

Outputs include `selections.json`, `evidence.json`, per-parent `parents.csv`, per-draw `candidates.csv`, direct `timed.csv` and aggregate `summary.json`. Preserve the local force and replay files if rechecking individual decisions.
