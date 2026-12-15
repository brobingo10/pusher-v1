# Validation parents with no previous stable daughter

The release records 102 validation parents as `no_stable_daughter`. Previous acquisition attempts failed to store a stable daughter for these parents. That history selects a difficult cohort. Both arms received all 102 screened parents, the same four draws per parent and the same selector, budget, relaxation and endpoint tests as the primary experiment. The study seed was 29. The conditioned sampler used signed force geometries one at a time to limit memory. [Paired report](reports/physical-unsolved/comparison.json)

**The most consistent benefit here was shorter relaxation.** The model saved 7.01 BFGS updates per draw [3.92, 10.22]. It also produced four more distinct grid-strict minima. The latter result is sensitive to a few parents and to how final stability is assessed.

## Outcomes

| Metric | v1.0 | Conditioned |
| --- | ---: | ---: |
| Proposals | 408 | 408 |
| Start lower by over 1 meV/atom | 211 | 232 |
| Nonconverged | 49 | 42 |
| Returned to parent | 25 | 28 |
| Other non-lowering endpoints | 4 | 6 |
| Distinct lower candidates checked | 252 | 258 |
| Real-space instability | 196 | 205 |
| Real-space conflict | 26 | 23 |
| Inconclusive | 12 | 9 |
| Qualified groups including tolerance only | 18 | 21 |
| **Distinct strict minima** | **16** | **20** |
| Strict draws including duplicates | 20 | 27 |
| Parents with a strict minimum | 13 | 17 |
| Parents with multiple strict minima | 3 | 3 |
| Strict groups nonnegative on every additional point | 5 | 6 |

The difference in distinct strict minima per parent was +0.039 [0.000, +0.088] using the same 20,000 paired formula resamples as in the main study. Only six parents changed their number of strict groups. All six changed by one. Five gained one and one lost one. For scale, under equally likely gain and loss signs the exact two-sided probability of a split at least this uneven is 14/64, or 0.219. This exploratory check supports caution with the bootstrap boundary at zero.

Structure matching paired 13 of the 16 baseline strict groups with 13 of the 20 conditioned groups. At the draw level 17 matched the same strict structure, two hit different strict structures, eight gained strict status and one lost it. The 17 common strict draws on ten parents had site-aligned final fields. Their average soft amplitude error fell by 0.0154 Å [0.0049, 0.0275]. The soft angle difference of −1.80° [−8.18°, +2.43°] was uncertain. [Draw transitions](reports/physical-unsolved/transitions.csv) · [Displacement measurements](reports/physical-unsolved/paths.json)

## Which structures changed the result?

All five added parents had a small negative at an additional near-Γ point in at least one force cell. The table shows the baseline result for the draw corresponding to the conditioned strict representative. For the last row, the reported extra frequency belongs to v1.0, the only strict arm on that parent.

| Parent | Strict groups, v1.0 → conditioned | What changed | Worst additional THz |
| --- | ---: | --- | ---: |
| mp-1217487 | 0 → 1 | The 42-site draw converged under conditioning | −0.0068 |
| mp-1227712 | 0 → 1 | Matching BaSr₃Mn₄O₁₂ group, previously inconclusive | −0.0596 |
| mp-2219156 | 0 → 1 | The 39-site MgMn₄O₈ draw converged under conditioning | −0.0608 |
| mp-2225918 | 0 → 1 | A different MgFeAgO₂ structure passed | −0.0150 |
| mp-37307 | 0 → 1 | A geometric match to a Na(WO₃)₂ candidate with force-cell conflict | −0.0672 |
| mp-8632 | 1 → 0 | The strict V endpoint was lost | −0.0330 |

The BaSr₃Mn₄O₁₂ gain accounts for four of the eight newly strict draws. All four fell into one matching geometric group per arm. The v1 residual-force ordering selected a 40-site representative for the baseline and a 20-site representative for conditioning. The former failed mesh agreement. The latter passed the standard checks. A difference in strict count can reflect representative selection even when both methods visit geometrically equivalent structures.

One conditioned MgAlCrO₄ result on mp-2228023 had a mesh minimum of +0.0479 THz but reached **−0.1103 THz** with the 3³ force cell at fractional wavevector (−1, −1, −1)/128. The worst 4³ value was −0.0346 THz at a different wavevector. This was the only supplementary crossing below −0.10 THz in this comparison. The [catalog](reports/physical-unsolved/catalog.csv) flags it. Both arms found different strict structures on this parent. The flag did not change the official v1 result.

Among conditioned strict structures absent from the v1 strict set, one remained nonnegative at every additional point. This was a 48-site Mo configuration from mp-1180307 with a calculated energy change of −100.29 meV/atom and a lowest extra frequency of +0.00281 THz. The corresponding v1 draw also reached a grid-strict Mo structure, with a different geometry. The entire supplemental nonnegative set consists of this conditioned Mo structure and five structures matched across both arms. None of this establishes first-principles stability.

[Individual representative decisions](reports/physical-unsolved/representatives.csv) · [Off-grid audit](reports/physical-unsolved/offgrid.csv) · [Mode character](reports/physical-unsolved/character.json)

## Costs

The 408 draws used 394 encodings and 3,264 velocity evaluations in each arm. Probing added 1,780 force geometries on 39,924 atoms. Mean end-to-end relaxation distance fell from 0.614 to 0.579 Å, and mean path length from 1.733 to 1.638 Å. The 2,859 saved BFGS updates outweighed the probes in force counts before verification. More representatives required final measurements under conditioning. Total force work rose by 1.65%. The estimated cost per strict minimum fell because the strict denominator grew from 16 to 20.

| Work | v1.0 | Conditioned |
| --- | ---: | ---: |
| BFGS steps | 54,876 | 52,017 |
| Probes and relaxation, recorded force calls | 56,127 | 55,021 |
| Endpoint force calls | 56,641 | 59,604 |
| All force calls | 112,768 | 114,625 |
| All evaluated atoms | 70,287,553 | 75,037,836 |

| Cost per distinct strict minimum | v1.0 | Conditioned | Ratio [95% interval] |
| --- | ---: | ---: | ---: |
| Probe and relaxation calls | 3,508 | 2,751 | 0.784 [0.550, 0.996] |
| **All force calls** | **7,048** | **5,731** | **0.813 [0.571, 1.031]** |
| **Evaluated atoms** | **4,392,972** | **3,751,892** | **0.854 [0.596, 1.101]** |
| Summed stage seconds | 1,243 | 1,054 | 0.848 [0.598, 1.077] |

If all supplementary points must also be nonnegative, cost rises to 22,554 → 19,104 force calls per retained minimum. The ratio is 0.847 [0.448, 1.040]. Only 19,642 of 20,000 resamples had defined cost ratios for this rare outcome. [Secondary criterion and intervals](reports/physical-unsolved/offgrid.json)

### Two interrupted baseline jobs

Two processes ended with exit status 143. Both were resumed on the same sealed starts and runtime specification. All 408 attempts in each arm completed. No new sample was substituted.

- On mp-1110812 the first three relaxation results and the fourth reference were already recorded. Restarting the fourth relaxation added 27 returned evaluations on 20 atoms. An in-flight relaxation call without a returned record cannot be quantified.
- On mp-1207458 the Pusher force-cell meter recorded one signed calculation before termination that never returned to the external meter. We charged that attempt as failed and included the successful remeasurement. It cost an additional 162 evaluated atoms.

The recorded excess was 28 calls on 702 evaluated atoms. At the uninterrupted protocol cost the baseline would have used 112,740 calls, or 7,046.25 per strict minimum. The corresponding cost ratio is 0.8134 compared with 0.8132 including retries. To estimate missing stage time we used the interval between phase start and the last pre-interruption trace flush, 49.41 and 24.06 seconds respectively. Neither interrupted parent had a strict hit in either arm. [Interruption records](reports/physical-unsolved/interruptions.json) · [Parent totals](reports/physical-unsolved/parents.csv)
