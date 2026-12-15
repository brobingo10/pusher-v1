# Quartic correction and single-proposal comparisons

These exploratory comparisons use the same 34 labeled validation parents and seeds 29, 47 and 83. Each arm uses the original Portfolio selector, paired randomness, eight velocity evaluations per draw, displacement caps and v1.0 final qualification. The quartic comparison reuses the original four-draw v1.0 evidence. The single-proposal runs use a fresh baseline. Counts remove duplicate structures within each budget unless explicitly pooled. [Study plan](PROTOCOL.md) · [Probe and model definitions](METHODS.md) · [Work and uncertainty](reports/overview.csv)

## Radius only, one signed pair per draw

The [quartic readout](anharmonic/radial.py) preserves the signed soft direction from the production v1.0 sampler. It evaluates a force pair along that direction and solves for a radius using the mapped harmonic curvature and the measured even and odd force residuals. The pair belongs to the draw, so all four draws incur it even when a mode set repeats. The control has no fitted parameters.

### Seed 29

The large gain in lower-energy starts did not lead to more strict minima. Mean initial maximum force fell from 0.754 to 0.369 eV/Å, a change of −0.385 [−0.720, −0.119]. Yet BFGS needed 16 more steps over the 136 attempts. The paired change per draw was +0.12 steps [−4.07, +4.83].

| Outcome | v1.0 | Quartic |
| --- | ---: | ---: |
| Starts lower than the parent | 106 | 131 |
| Starts lower by over 1 meV/atom | 89 | 105 |
| Nonconverged draws | 12 | 12 |
| Distinct lower candidates measured | 96 | 96 |
| Strict draws | 62 | 62 |
| Parents with a strict group | 25 | 24 |
| **Distinct strict minima** | **44** | **43** |
| Nonnegative at every additional point | 23 | 25 |
| Additional probe geometries | 0 | 272 |
| Total force evaluations | 41,949 | 42,657 |
| **Force evaluations per strict minimum** | **953** | **992** |
| Evaluated atoms per strict minimum | 784,365 | 832,117 |

The paired difference was −0.029 strict minima per parent [−0.147, +0.088]. Among the 57 aligned paired draws reaching the same strict structure, the soft amplitude error fell by 0.0180 Å [0.0005, 0.0368]. Soft angle was unchanged. The ratio of total force evaluations per strict group was 1.041 [0.949, 1.151]. More generally, timings of secondary controls and the original control were measured at different times on shared devices. This can materially affect elapsed seconds even for identical starts. Force calls and evaluated atoms are the main cost measures.

The two arms shared 40 strict groups under the usual v1.0 tolerances. The quartic comparison gained TcB₄ and PmAs₃ groups, lost Ac₃Cl, Yb₂Ru and LiHO₂ groups and switched to a different strict Ru₃W₃C₂ group. TcB₄ was the only quartic-exclusive structure to pass all extra points on this seed. No strict group in this comparison crossed −0.10 THz at the additional points. [Paired report](reports/physical-quartic/comparison.json) · [Paths](reports/physical-quartic/paths.json) · [Catalog](reports/physical-quartic/catalog.csv)

### All three seeds

**The radius correction lowered the starting energy much more often, with no net gain in strict minima.** Starts below the parent rose from 307 to 394 out of 408. Drops greater than 1 meV/atom rose from 257 to 318. The mean maximum initial force fell from 0.795 to 0.365 eV/Å. Still, 45 quartic draws and 39 baseline draws failed to converge. BFGS took 79 additional steps in total, a change of +0.19 per draw [−3.20, +3.81].

Each entry reads **v1.0 → quartic**. The first three rows use 34 independent four-draw budgets per arm. The pooled row charges all work and removes repeat visits across seeds within each parent.

| Budget | Strict minima | Parents solved | Strict draws | Calls per strict minimum | Atoms per strict minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29 | 44 → 43 | 25 → 24 | 62 → 62 | 953 → 992 | 784,365 → 832,117 |
| 47 | 40 → 39 | 25 → 24 | 63 → 60 | 1,010 → 1,016 | 808,161 → 789,507 |
| 83 | 33 → 35 | 23 → 23 | 58 → 59 | 1,214 → 1,145 | 1,000,901 → 920,798 |
| **102 budgets** | **117 → 117** | **73 → 71** | **183 → 181** | **1,046 → 1,046** | **853,575 → 844,442** |
| Pooled by parent | 70 → 70 | 27 → 28 | 183 → 181 | 1,749 → 1,748 | 1,426,689 → 1,411,425 |

Quartic won six budgets and lost six. The paired difference was 0.000 strict minima per budget [−0.078, +0.078]. The arms shared 108 of the 117 within-budget strict groups and 63 of the 70 pooled groups. On 164 draws reaching a common site-aligned strict structure, soft amplitude error changed by −0.0125 Å [−0.0314, +0.0088]. The soft direction was unchanged by construction. [Paired results](reports/quartic-all/comparison.json) · [Path analysis](reports/quartic-all/paths.json) · [Draw transitions](reports/quartic-all/transitions.csv)

The correction spent 816 probe evaluations on 18,362 atoms. Pre-verification work rose from 49,350 to 50,245 calls. Final measurements used 930 fewer calls, leaving 122,404 → 122,369 in total. The per-minimum ratio was 0.9997 [0.9365, 1.0711] for calls and 0.989 [0.903, 1.083] for evaluated atoms. Summed stage time fell from 299 to 273 seconds per minimum, ratio 0.912 [0.827, 1.001]. Timing varied with device load and the measured force work did not show a corresponding saving. [Parent costs](reports/quartic-all/parents.csv)

Across separate budgets, 66 v1.0 and 70 quartic minima were nonnegative on all supplementary points. The difference per budget was +0.039 [−0.059, +0.137]. None crossed −0.10 THz. Among the seven structures exclusive to each arm after pooling, three per arm passed every supplementary check on all their strict occurrences. As a second budget after an independent v1.0 seed, quartic added 0.495 strict minima per parent versus 0.490 with another v1.0 budget. The paired difference of +0.005 [−0.064, +0.069] gives little evidence of complementarity. [Sensitivity](reports/quartic-all/offgrid.json) · [Catalog](reports/quartic-all/catalog.csv) · [Additional discoveries](reports/quartic-all/discovery.json)

## One proposal per parent

This is the literal one-shot setting. Both generators request a fresh Portfolio schedule with `samples=1`. Portfolio samples directly from the learned distribution. Taking the first draw of a four-draw schedule would instead allow a deterministic anchor. The schedule changes both the chosen modes and the computational workload, so compare methods within a row.

Each cell reads **v1.0 → v1.1**. With one draw per parent, the number of strict minima equals the number of successful parent budgets. For the final row, we deduplicated the three proposals per parent after all three runs had ended.

| Study seed | Strict minima | Probe geometries | Total force evaluations | Calls per strict minimum | Atoms per strict minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29 | 15 → 14 | 0 → 144 | 8,989 → 9,263 | 599 → 662 | 332,905 → 376,767 |
| 47 | 16 → 17 | 0 → 142 | 8,462 → 8,600 | 529 → 506 | 279,452 → 263,131 |
| 83 | 16 → 13 | 0 → 138 | 9,126 → 8,835 | 570 → 680 | 322,808 → 372,858 |
| **102 budgets** | **47 → 44** | **0 → 424** | **26,577 → 26,698** | **565 → 607** | **311,271 → 331,707** |
| Pooled by parent | 26 → 25 | 0 → 424 | 26,577 → 26,698 | 1,022 → 1,068 | 562,682 → 583,805 |

**No advantage emerged for a single proposal.** The strict success rate changed from 46.1% to 43.1%, a paired difference of −2.94 percentage points [−7.84, 0.00]. The arms reached the same strict group in 42 budgets. The conditioned model gained two and lost five. Those seven changes came from only four parents. Across seeds, both methods solved 21 of the 34 parents. All 25 distinct strict structures found by v1.1 had a match among the 26 found by v1.0. [Paired comparison](reports/single/comparison.json) · [Transitions](reports/single/transitions.csv) · [Pooled catalog](reports/single/catalog.csv)

**Better starts within shared basins.** The number of starts downhill by more than 1 meV/atom increased from 70 to 77. For the 38 paired draws on 19 parents with aligned endpoints at the same strict minimum, soft amplitude error fell from 0.2042 to 0.1892 Å, Δ −0.0150 [−0.0280, −0.0028]. Mean soft direction error fell from 25.56° to 22.41°, Δ −3.15° [−5.30°, −1.22°]. These are conditional measurements on successes in both arms. Across all 102 draws per arm, BFGS saved an estimated 2.01 steps per draw with an interval spanning zero [−4.89, +8.96]. [Path analysis](reports/single/paths.json)

**Work per minimum.** The extra 424 force evaluations on 6,940 atoms exceeded the 205 saved relaxation steps and 98 saved endpoint calls. The per-minimum ratio was 1.073 [0.996, 1.200] for force evaluations, 1.066 [0.998, 1.170] for evaluated atoms and 1.059 [0.995, 1.166] for summed stage time. Pooling by parent gave a force-call ratio of 1.045 [0.986, 1.144]. [Parent totals](reports/single/parents.csv) · [Individual attempts](reports/single/attempts.csv)

One v1.1 sampling process stopped on seed 83 at mp-1186535 after the plan and screened parent were stored and before a draw or receipt was written. It resumed with the identical plan, seed and mode IDs. The totals include the successful proposal. Any unrecorded part of the first attempt could add at most four force evaluations on 16 atoms. Charging this upper bound raises the cost from 606.77 to 606.86 per minimum, leaving the ratio at 1.073 to three decimals. The interrupted partial sampling time is unknown. [Interruption record](reports/single/proposal-interruption.json)

**Sensitivity and discovery.** At the extra reciprocal-space points, 26 baseline and 23 conditioned strict hits remained nonnegative. Neither arm had an extra frequency below −0.10 THz. The single baseline-only pooled structure, Ac₃Cl, reached −0.0141 THz at a supplementary point. As a second one-proposal budget after an independent v1.0 seed, v1.1 added 0.172 strict minima per parent versus 0.196 for v1.0. The cost per additional discovery was higher, ratio 1.148 [1.003, 1.416]. These are exploratory comparisons on the same 34 parents. [Off-grid checks](reports/single/offgrid.json) · [Extra frequencies](reports/single/offgrid.csv) · [Second-budget discoveries](reports/single/discovery.json)
