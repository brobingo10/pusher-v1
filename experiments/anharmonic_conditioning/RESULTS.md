# Does anharmonic conditioning improve Pusher?

**Keep v1.0 as the default and make [v1.1](models/MODEL_CARD.md) opt-in.** The learned force responses improve amplitude prediction in favorable subspaces and make more starts downhill. The primary matched experiment found no gain in distinct strict minima or cost per minimum. This is a comparison on validation data under the original Pusher potential and endpoint protocol.

## Results at a glance

The table reads **v1.0 → alternative**. Each row has 102 parent budgets per arm. Labeled rows cover the same 34 parents with three seeds. Prior misses cover 102 other validation parents with one seed. Each count removes duplicates within a parent budget. The force totals include failed attempts, probe geometries and endpoint checks. The quartic row reuses the four-proposal v1.0 baseline.

| Alternative | Proposals per budget | Extra probes | Distinct strict minima | Calls per minimum | Cost ratio [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| [v1.1, labeled](#replication-on-the-same-34-parents) | 4 | 1,820 | 117 → 116 | 1,046 → 1,052 | 1.005 [0.932, 1.081] |
| [v1.1, labeled](#one-proposal-per-parent) | 1 | 424 | 47 → 44 | 565 → 607 | 1.073 [0.996, 1.200] |
| [Quartic, labeled](#quartic-correction) | 4 | 816 | 117 → 117 | 1,046 → 1,046 | 1.000 [0.936, 1.071] |
| [v1.1, prior misses](PRIOR_MISSES.md) | 4 | 1,780 | 16 → 20 | 7,048 → 5,731 | 0.813 [0.571, 1.031] |

The [machine-readable table](reports/overview.csv) gives per-seed, pooled and supplementary results. A ratio below one means fewer force evaluations per minimum. All four intervals include one.

## What changed

The [trained conditioning model](models/joint-pes.pt) reads a signed pair of frozen-TACE forces along one physical ray per selected eigenspace. It subtracts the parent residual and the mapped harmonic response. The resulting scalars and vectors inform the joint velocity at every step. The bank is acquired once per distinct selection. Each proposal budget is sealed before any relaxation or final phonons. The selector, original random source, eight-step transport and soft displacement bounds are fixed.

The masked training run reproduced all 16 velocity tensors of the shipped checkpoint exactly. Development used 7,769 training scans and 942 joint views. The primary choice was fixed using training-only formula folds. Replications use the same trained velocity and new paired Portfolio random streams. [Study plan](PROTOCOL.md) · [Training and evaluation](METHODS.md) · [Provenance](reports/provenance.json)

![Changes in distinct strict minima and total work per minimum across paired validation budgets](reports/physical.png)

## Displacements

- **Amplitude** improved on the training folds by 8.6%. On validation the distributional amplitude score fell from 0.9308 to 0.9052 for parent-only selection, Δ −0.0256 [−0.0837, +0.0360]. With archive-informed selections the score fell from 0.9539 to 0.8887, Δ −0.0652 [−0.1097, −0.0210]. Lower is better. The latter diagnostic uses target information in choosing the subspace.
- **Direction** was almost unchanged on the parent-only coefficient view. Neither projected angular interval excluded zero. Exploratory full-field comparisons found small gains. A separate invariant-only refit performed similarly, leaving weak evidence that the added vector readout is needed.
- **Starting energy** improved on actual Portfolio starts. In three four-draw budgets on 34 labeled parents, 287 of 408 starts dropped more than 1 meV/atom below their expanded parent, versus 257 for v1.0. Swapping only the radius gave 281 and swapping only direction gave 261. The swaps were diagnostic and never used to select outputs.

Shorter displacements accounted for 20 of these 30 net gains. A [single scale learned on training folds](DIAGNOSTICS.md#is-this-just-a-common-increase-in-radius) reproduced the model's clipping rate on parent-only validation but missed its improvement in amplitude score. Reassigning scalar probe responses to the wrong modes in each view also worsened amplitude scores. This supports a role for the individual measurements.

![Conditioning effects on amplitude, direction and initial energy](reports/conditioning.png)

[Full diagnostics and probe timing](DIAGNOSTICS.md) · [Model and feature ablations](reports/coefficients/scores.csv)

## Fixed-budget daughter generation

In the [primary paired comparison](PRIMARY.md), 41 structures matched across arms. The learned model added two strict groups and missed three relative to the shipped model. Every strict representative passed independent full-grid replay. Strict means qualification under Pusher v1.0 with all four retained mesh minima nonnegative. Counts exclude tolerance-only groups and unresolved endpoints.

| Seed 29 on 34 labeled parents | v1.0 | Conditioned |
| --- | ---: | ---: |
| Strict draws / 136 | 62 | 62 |
| Parents reaching a strict group | 25 | 25 |
| Distinct strict minima | 44 | 43 |
| Extra proposal force evaluations | 0 | 598 |
| Total force evaluations per strict minimum | 953 | 990 |
| Evaluated atoms per strict minimum | 784,365 | 830,368 |

The paired yield difference was −0.029 minima per parent [−0.118, +0.059]. Trials on a small cohort cannot rule out useful effects or establish equal performance. On 56 site-aligned draws reaching a common strict daughter, mean soft amplitude error fell by 0.0157 Å [0.0024, 0.0323]. Angle error fell by 1.82° with an interval spanning zero. The improved amplitude in this selected subset did not lead to fewer optimizer steps overall.

A supplementary audit using stored forces found small negative frequencies between mesh points. Only 23 v1 and 24 conditioned groups were nonnegative at all extra points. None fell below −0.10 THz. This uncertainty is one reason to avoid treating grid qualification as proof of continuous or first-principles stability. [Primary catalog](reports/physical-s29/catalog.csv)

## Replication on the same 34 parents

The sign of the difference changed with the Portfolio seed. Methods in each cell are ordered **v1.0 → conditioned**. Each budget has four starts. Strict counts within a budget remove duplicate structures under the v1 matcher. Intervals resample entire formulas with their seeds and draws together.

| Study seed | Distinct strict | Parents solved | Strict draws | Force evaluations per strict minimum | Evaluated atoms per strict minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| 29 | 44 → 43 | 25 → 25 | 62 → 62 | 953 → 990 | 784,365 → 830,368 |
| 47 | 40 → 38 | 25 → 24 | 63 → 59 | 1,010 → 1,034 | 808,161 → 785,169 |
| 83 | 33 → 35 | 23 → 24 | 58 → 60 | 1,214 → 1,147 | 1,000,901 → 913,286 |
| **102 separate parent budgets** | **117 → 116** | **73 → 73** | **183 → 181** | **1,046 → 1,052** | **853,575 → 840,580** |
| Deduplicated across seeds per parent | 70 → 72 | 27 → 28 | 183 → 181 | 1,749 → 1,694 | 1,426,689 → 1,354,267 |

The repeated four-draw comparison gives Δ −0.010 distinct strict minima per budget [−0.078, +0.059]. Conditioning won seven budgets and lost eight. It matched 104 of the baseline's 117 strict groups. The draw-level comparison recorded 164 hits on the same strict structure, six hits on different strict structures, 11 gains, 13 losses and 214 draws where neither was strict. Conditioning increased nonconvergence from 39 to 45 draws. The number of tolerance-only groups changed from nine to five and inconclusive groups from four to nine. Every attempt contributes to the cost, including these failures.

Pooling discoveries across seeds removes repeated visits to the same minimum while charging all 12 attempts. It gives 64 shared minima, eight specific to conditioning and six specific to v1.0. The difference of +0.059 per parent [−0.088, +0.206] is uncertain. The pooled comparison combines three independent four-draw budgets. A single Portfolio call requesting 12 draws could choose a different schedule. [Complete comparison](reports/labeled/comparison.json) · [Per-parent totals](reports/labeled/parents.csv) · [Attempts](reports/labeled/attempts.csv)

The extra parent solved after pooling was Hg₄Pt (mp-936). In all three seeds v1.0 reached a matching geometry that passed only the −0.10 THz tolerance. The conditioned representative on seed 83 passed the stricter grids but had −0.0090 THz at an extra point. A newly strict parent can reflect a change in a final frequency without a new geometric discovery.

### Why the total cost stayed close

The learned model used 1,820 extra force evaluations on 44,308 atoms. Relaxation steps fell by just 173, from 48,126 to 47,953. Including all references and rebuilt endpoints, pre-verification calls rose from 49,350 to 50,997. The model then sent 268 distinct lower candidates to final measurement versus 275 for v1.0. This reduced final force-cell evaluations from 73,054 to 71,000, offsetting the extra pre-verification work. Both arms had 398 parent encodings, 3,264 velocity evaluations and no failed calculator calls.

| Work per within-budget strict minimum | v1.0 | Conditioned | Conditioned / v1.0 [95% interval] |
| --- | ---: | ---: | ---: |
| Probes, references and relaxation | 421.8 | 439.6 | 1.042 [0.968, 1.118] |
| Total force evaluations | 1,046.2 | 1,051.7 | 1.005 [0.932, 1.081] |
| Total evaluated atoms | 853,575 | 840,580 | 0.985 [0.879, 1.096] |
| Summed stage seconds | 299.3 | 289.8 | 0.968 [0.867, 1.072] |

Work totals across both successful and failed draws were 122,404 → 121,997 force evaluations on 99,868,250 → 97,507,249 evaluated atoms. The denominators differ by one strict minimum. Timings include the actual proposal, relaxation, final force-cell and CPU verification stages. They sum overlapping stages on shared hardware. The warm sampler alone took 3.09 times as long on GPU and 19.20 times as long on one CPU thread. The full cost ratios give little evidence of an efficiency change.

### Within common basins

Across the three seeds, 157 paired draws on 27 parents reached matching strict groups with aligned endpoints. Average soft amplitude error fell from 0.2784 to 0.2648 Å, Δ −0.0136 [−0.0281, −0.0018]. Soft angle error fell from 25.53° to 23.95°, Δ −1.58° [−3.65°, +0.12°]. The full-field angle change was −1.97° [−3.93°, −0.42°]. Full-field orientation also depends on the ratio of the soft amplitude to the fixed transverse noise. These findings are conditional on paired success. Across all attempts, mean BFGS steps changed by −0.42 [−3.52, +2.60]. [Path analysis](reports/labeled/paths.json) · [Within-draw transitions](reports/labeled/transitions.csv)

### Does conditioning complement another v1.0 seed?

Take one v1.0 portfolio as a common starting set. For the second independent four-draw budget, a new v1.0 seed added 0.490 strict minima per parent. Conditioning on exactly the same second seed added 0.510, Δ +0.020 [−0.025, +0.069]. The second-budget cost per additional strict discovery was 2,448 versus 2,346 force evaluations, ratio 0.958 [0.857, 1.058]. These averages use all six orders of two different seeds, clustering by the same 34 formulas. Both portfolios were fixed independently before comparing discoveries. This optional calculation did not show a dependable complementarity advantage. [Additional discoveries](reports/labeled/discovery.json)

### Stability between mesh points

Across separate budgets the [additional endpoint checks](reports/labeled/offgrid.json) left 66 of 117 v1.0 and 64 of 116 conditioned strict groups nonnegative at every sampled point. The paired change was −0.020 per budget [−0.098, +0.069]. The corresponding force costs were 1,855 and 1,906 per retained group, ratio 1.028 [0.902, 1.166]. All flagged representatives had at least one negative near Γ. None was below −0.10 THz on the extra points. The median mass-weighted translation power at each arm's flagged minima exceeded 99.99%. [Mode character](reports/labeled/character.json)

Twenty-seven structures per arm appeared in more than one budget. Among those repeats, six v1.0 and nine conditioned groups had both negative and nonnegative supplementary minima. Across all unique structures 39 per arm had at least one all-nonnegative occurrence. Requiring **every** observed strict representative of the group to pass left 33 v1.0 and 30 conditioned groups. Only one of the eight structures exclusive to the conditioned arm passed this latter check. These differences include variation in relaxed coordinates and representative cell size under the fixed structure matcher. The [catalog](reports/labeled/catalog.csv) records the first representative and the range across all its observed strict matches.

## Validation parents with no previously stable daughter

A [separate experiment](PRIOR_MISSES.md) covered all 102 validation parents with this acquisition history. It used one four-draw budget per parent, seed 29. Conditioning saved **7.01 BFGS steps per draw** [3.92, 10.22]. It added 1,780 probe geometries but saved 2,859 optimizer steps. More lower candidates needed final verification. Total recorded force work rose from 112,768 to 114,625 calls.

| Metric over 408 draws per arm | v1.0 | Conditioned |
| --- | ---: | ---: |
| Parents reaching a strict group | 13 | 17 |
| Distinct strict minima | 16 | 20 |
| Force evaluations per strict minimum | 7,048 | 5,731 |
| Evaluated atoms per strict minimum | 4,392,972 | 3,751,892 |
| Groups nonnegative on all additional points | 5 | 6 |

The ratio of total calls per strict minimum was 0.813 [0.571, 1.031]. Only six parents changed counts. Five gained one and one lost one, giving a two-sided exact sign probability of 0.219. All five added parents showed at least one negative frequency at a supplementary near-Γ point. A different conditioned representative, MgAlCrO₄, reached −0.1103 THz beyond the standard meshes. This result warrants further checking. The original v1 decisions remain intact.

Two baseline jobs were interrupted and resumed from the identical proposals. The totals include 28 additional recorded calls on 702 atoms. An in-flight relaxation call without a returned record cannot be measured. Excluding the recorded retries would give 7,046 calls per baseline minimum. [Paired comparison](reports/physical-unsolved/comparison.json) · [Catalog and extra checks](reports/physical-unsolved/catalog.csv) · [Cost reconciliation](reports/physical-unsolved/interruptions.json)

## Quartic correction

The [untrained radius correction](CONTROLS.md#all-three-seeds) put 394 of 408 starts below their parent versus 307 for v1.0. Despite the lower starting forces, the correction added 79 BFGS steps and required 816 probe evaluations. Both arms found 117 strict minima across separate budgets and 70 when pooled by parent. Including endpoint checks, the totals were 122,404 baseline and 122,369 quartic calls. The ratio per strict minimum was 0.9997 [0.9365, 1.0711]. The improvement in initial energy did not predict a gain in distinct minima or cost efficiency.

## One proposal per parent

The [single-proposal comparison](CONTROLS.md#one-proposal-per-parent) used a fresh Portfolio call per parent and seed, with one proposal requested in both arms. This avoids the anchor available to multi-draw portfolios. v1.0 succeeded in 47 of 102 budgets and v1.1 in 44, a change of −2.94 percentage points [−7.84, 0.00]. After pooling by parent, all 25 strict structures from v1.1 had a match among v1.0’s 26. Both solved 21 of the 34 parents.

The model improved starting displacements in the 38 common successes with aligned endpoints. Mean absolute soft amplitude error fell by 0.0150 Å [0.0028, 0.0280] and soft angle error fell by 3.15° [1.22°, 5.30°]. Conditioning required 424 recorded probe evaluations and saved 205 BFGS steps. Across all draws the force cost rose from 565 to 607 evaluations per strict minimum, ratio 1.073 [0.996, 1.200]. An interrupted proposal could add at most four unrecorded force evaluations in total. [Per-parent evidence](reports/single/parents.csv) · [Matched structures](reports/single/catalog.csv) · [Interruption bound](reports/single/proposal-interruption.json)

## Integration decision

Ship the [training-selected checkpoint](models/MODEL_CARD.md) as an optional v1.1 model for studies of the force response or displacement accuracy. Keep v1.0 for routine searches and one-proposal generation. The evidence supports better amplitude estimates in some settings. Gains in direction depend on the selected subset, and neither learned conditioning nor the quartic correction delivered a substantial, reproducible improvement in strict minima or force cost per minimum. The shorter relaxations on previously unsuccessful parents are promising but come from one seed, with sensitivity to near-zero frequencies. No additional experiments were opened.

The [solver interface](INTEGRATION.md) permits a future shortcut solver to reuse one set of signed probes for a given parent and selection. The published results use eight Euler evaluations. No jointly trained shortcut is included in these comparisons.
