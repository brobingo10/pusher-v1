# What the extra force measurements predict

![Changes in mode amplitude and direction scores, and counts of lower-energy starts](reports/conditioning.png)

A signed force pair gives useful information about energy changes and typical displacement sizes. The evidence that it predicts the correct direction is weaker. Differences in **starting** energy and similarity to an archived displacement measure separate things. For the deployment decision, use the [physical comparison](RESULTS.md).

## The scans contain an extrapolation signal

We retained all 7,769 training paths from 1,207 parents, including searches without a stable daughter. There were 1,978 capped and 75 extended paths. The second measured radius a ranged from 0.0329 to 0.105 Å, with median 0.075 Å. Neither of the larger radii entered the predictors.

| Correct sign of the energy change | At 2a | At 10a/3 |
| --- | ---: | ---: |
| Harmonic Taylor expansion | 67.2% | 44.8% |
| Direct expansion through fourth order using the pair | 94.4% | 88.9% |
| Harmonic and parent features, held-out formula folds | 71.5% | 62.6% |
| Same regression with the signed residuals | 91.3% | 84.2% |

The regression gains were 19.8 percentage points [18.0, 21.7] and 21.6 points [19.7, 23.5]. When the two signs differed in energy by more than 0.1 meV/atom, the even force residual predicted the favorable sign with parent-weighted accuracy 97.0% at 2a and 88.3% at 10a/3. Only 650 and 862 of 7,769 paths met these thresholds. Most paths offer little measurable sign preference, and choosing between signs along a known ray is easier than choosing a general direction. [Scan measurements](reports/scans.json)

## Fitted velocity and validation

Training-fold scores average all three fits on 351 held-out training parents. Validation uses the production training seed 13 and all 34 labeled validation parents. Lower scores are better. A unit-direction score of 0 would require a perfect deterministic direction. The distributional energy score and physical TACE energy have different definitions.

| Velocity | Fold amplitude | Fold direction | Parent-only amplitude | Parent-only direction | Archive amplitude | Archive direction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.0 | 0.7353 | 0.6243 | 0.9308 | 0.6465 | 0.9539 | 0.6613 |
| Scalar | 0.6873 | 0.6224 | 0.9011 | 0.6457 | 0.9111 | 0.6598 |
| Invariants | 0.6755 | 0.6230 | 0.8885 | 0.6462 | 0.8857 | 0.6591 |
| Invariants + vectors | 0.6737 | 0.6230 | 0.8898 | 0.6459 | 0.8832 | 0.6590 |
| Mixed | 0.6795 | 0.6243 | 0.8919 | 0.6466 | 0.9104 | 0.6619 |
| Scaled invariants | 0.6729 | 0.6228 | 0.8921 | 0.6460 | 0.8847 | 0.6592 |
| **Scaled invariants + vectors** | **0.6723** | 0.6231 | 0.9052 | 0.6465 | 0.8887 | 0.6602 |
| Scaled mixed | 0.6778 | 0.6243 | 0.8997 | 0.6471 | 0.9175 | 0.6628 |

The primary model was selected by training-fold amplitude score. It reduced that score by 8.6% and reduced Cartesian RMS score from 0.1425 to 0.1225 Å. The fold direction difference was −0.0012 [−0.0028, +0.0004]. The validation control reproduced the published v1 per-view signed and amplitude scores to within 2.4 × 10⁻⁷. [Training folds](reports/development.json) · [All validation variants and intervals](reports/coefficients/scores.csv)

### What carries over

Each cell below gives the primary model minus v1.0 and a paired 95% interval. The parent-only diagnostic had 53 views and seven near-zero target projections, leaving 30 parents with angular information. The archive diagnostic had 56 multi-mode views with no zero projections. It uses target-informed mode sets.

| Score | Parent-only selection | Archive selection |
| --- | ---: | ---: |
| Signed coefficients | −0.0170 [−0.0491, +0.0165] | −0.0289 [−0.0506, −0.0086] |
| Mode amplitudes | −0.0256 [−0.0837, +0.0360] | −0.0652 [−0.1097, −0.0210] |
| Unit directions | +0.00002 [−0.00456, +0.00426] | −0.00113 [−0.00591, +0.00295] |
| Cartesian RMS, Å | −0.0110 [−0.0512, +0.0325] | −0.0238 [−0.0559, +0.0115] |
| Capped proposal RMS, Å | −0.0050 [−0.0162, +0.0069] | −0.0098 [−0.0179, −0.0019] |

Caps matter. For the parent-only diagnostic, the parent-weighted fraction of clipped predictions rose from 50.1% to 61.0%. Half of the target projections would also clip. Applying the same caps to both sides changes the RMS score difference to −0.0048 Å [−0.0160, +0.0070]. In the archive view that difference is −0.0096 Å [−0.0176, −0.0019].

Across training seeds 13, 17 and 29 the amplitude changes averaged −0.0345 [−0.0892, +0.0233] on the parent-only view and −0.0690 [−0.1122, −0.0266] on the archive view. Both unit-direction intervals continued to include zero. [Training-seed analysis](reports/coefficients/scores.csv)

### Which inputs help

With the fitted primary weights fixed, enabling the measurements improved the three-fit archive amplitude score by 0.0875 [0.0358, 0.1420] over zeroed inputs. Enabling the new vector axes while keeping measured scalars changed it by just −0.0004 [−0.0092, +0.0075]. Refitting with only scaled invariants gave a better parent-only amplitude score than the primary by 0.0093 [0.0022, 0.0166]. The study therefore supports scalar conditioning more clearly than an additional vector readout. The validation results did not change the primary checkpoint.

The zero-query predictor trained on 4,949 training scans correlated only 0.28 and 0.34 with the actual two response channels on held-out training formulas. In the same CPU evaluation its amplitude score was 0.754, compared with 0.737 for the masked flow and 0.689 for genuine measurements through the same scalar weights. This particular estimator does not replace live measurements. [Estimator experiment](reports/estimator.json)

### Is this just a common increase in radius?

A [global scale fitted on training folds](reports/coefficients/global-scale.json) gave the same optimum for each of the three training seeds. Multiply the decoded v1 vector by 1.2214, then use the original limits. On the parent-only validation views this reproduced the clipping rate of the conditioned model quite closely, 60.9% versus 61.0%. It did not reproduce its amplitude scores.

| Amplitude score | v1.0 | Global scale | Conditioned | Conditioned minus global scale [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Parent-only | 0.9308 | 0.9486 | 0.9052 | −0.0434 [−0.1071, +0.0194] |
| Archive | 0.9539 | 0.9443 | 0.8887 | −0.0557 [−0.1064, −0.0055] |

We also moved the six measured scalar channels together to the wrong eigenspace of the same view. Each view kept its entire collection of measurements. Averaging over every nontrivial cyclic shift gave 101 shifts over 53 parent-only views and 114 over 56 archive views. Both models below used only invariant information in this check. Negative values mean that **giving each mode its own measurements helped**.

| Model and score, correct minus shifted | Parent-only | Archive |
| --- | ---: | ---: |
| Scaled invariant refit, amplitudes | −0.0296 [−0.0646, −0.0051] | −0.0675 [−0.1295, −0.0173] |
| Primary with vector axes disabled, amplitudes | −0.0312 [−0.0658, −0.0073] | −0.0645 [−0.1230, −0.0171] |
| Primary with vector axes disabled, allocation | −0.0247 [−0.0535, −0.0021] | −0.0427 [−0.0848, −0.0085] |
| Primary with vector axes disabled, unit direction | −0.0051 [−0.0121, +0.0002] | −0.0092 [−0.0186, −0.0018] |

The mode assignment carries information about **relative amplitudes**. It made almost no difference to the capped total RMS score on the parent-only view, Δ −0.00004 Å [−0.00047, +0.00041]. Assigning one mode's response to another can also create implausible combinations with the harmonic inputs. This post hoc perturbation tests whether a fitted model uses that assignment. It cannot establish how much a new parent will gain over v1.0. [Parent-only controls](reports/coefficients/mechanism-scheduled.json) · [Archive controls](reports/coefficients/mechanism-archive.json)

## Actual Portfolio proposals

Across three independent four-draw budgets on the same 34 parents, the learned model increased mean soft RMS from 0.1765 to 0.1835 Å. Mean angular change from the paired v1 proposal was 5.07° and median change was 3.26°. These numbers measure how much the generated field changed.

We also compared the full fields against all fixed-lattice archived displacements for each parent across commensurate cells. The finite-ensemble RMS score fell from 0.5881 to 0.5756 Å, Δ −0.0125 [−0.0232, −0.0025]. This score includes the full relaxed motion outside the proposed subspace. The unit-field direction score fell by 0.0046 [0.0003, 0.0094] and the translation-averaged axis score by 0.0102 [0.0009, 0.0210]. The wavevector power-share change was −0.0009 [−0.0070, +0.0049]. These small directional effects are exploratory. They were not consistently detected by the projected coefficient diagnostics. [Full-field comparisons](reports/portfolio.json)

### Radius and direction swaps

The following TACE energies come from a separate diagnostic on the sealed starts. Each column counts draws out of 408 for the three labeled budgets. Thresholds compare with the same expanded parent. The swaps preserve transverse noise and reapply the site limit.

| Radius | Direction | Below parent | Lower by over 1 meV/atom | Median change from parent in meV/atom |
| --- | --- | ---: | ---: | ---: |
| v1.0 | v1.0 | 307 | 257 | −2.98 |
| Conditioned | v1.0 | 321 | 281 | −4.42 |
| v1.0 | Conditioned | 312 | 261 | −3.15 |
| Conditioned | Conditioned | 328 | 287 | −4.62 |

The gain over 1 meV/atom was 7.35 percentage points [3.92, 11.27]. Most of that gain survived the radius-only swap. The conditioned energy beat v1 by over 0.01 meV/atom on 251 draws and lost by that margin on 113. The remaining 44 were effectively tied. [Labeled starts](reports/starts.json)

On the separate 102 previously unsuccessful validation parents, the count below the parent rose from 251 to 276 out of 408. The count lower by over 1 meV/atom rose from 211 to 232, a gain of 5.15 points [2.21, 8.09]. Both intermediate swaps produced 222 such starts. A useful direction change may depend on the parent population. [Previously unsuccessful starts](reports/starts-unsolved.json)

### Which changes in radius made the starts downhill?

The learned model increased mean RMS but shortened 124 of the 408 labeled starts. This subgroup accounted for 20 of the net 30 extra starts more than 1 meV/atom below the parent. In the quartic control, shrinking the radius accounted for 47 of 61 extra deep starts. The table partitions the original draws by the change in soft RMS for each model. Counts compare v1.0 with that alternative on the **same draws**.

| Model | RMS change | Draws | Mean RMS in Å | Below parent | Lower by over 1 meV/atom |
| --- | --- | ---: | ---: | ---: | ---: |
| Conditioned | Smaller | 124 | 0.180 → 0.139 | 61 → 86 | 49 → 69 |
| Conditioned | Larger | 170 | 0.126 → 0.173 | 153 → 147 | 121 → 131 |
| Conditioned | Unchanged | 114 | 0.247 → 0.247 | 93 → 95 | 87 → 87 |
| Mixed | Smaller | 110 | 0.175 → 0.128 | 54 → 80 | 43 → 59 |
| Mixed | Larger | 177 | 0.129 → 0.175 | 159 → 156 | 127 → 132 |
| Mixed | Unchanged | 121 | 0.248 → 0.248 | 94 → 95 | 87 → 87 |
| Quartic | Smaller | 179 | 0.210 → 0.132 | 91 → 173 | 79 → 126 |
| Quartic | Larger | 144 | 0.103 → 0.174 | 136 → 141 | 102 → 116 |
| Quartic | Unchanged | 85 | 0.230 → 0.230 | 80 → 80 | 76 → 76 |

In the 124 shortened learned starts, exchanging just the radius made 82 starts downhill, compared with 63 for the direction swap alone. We also reconstructed the quartic result from the roots of its fitted polynomial independently. There were 268 interior roots and 140 capped outputs. All 179 reductions in that model came from an interior root. The pattern is consistent with correcting excessive displacements. These descriptive groups are defined by each model's output and cannot support selection rules. Differences up to 10⁻⁶ Å count as unchanged. [Group statistics](reports/radius-changes.json) · [Per-draw radii and energies](reports/radius-changes.csv)

### Geometric limits in shared basins

The table uses the same 157 site-aligned draws on 27 labeled parents where both v1 and the primary model reached the same strict group. Each starting field is compared with the same projected mean endpoint. For the mixed and quartic controls we used the originally sealed starts, irrespective of where they ultimately relaxed. This measures geometric closeness to the chosen reference. It does not measure discovery.

| Start | Mean soft RMS, Å | Amplitude error, Å | Angle, degrees | Soft vector error, Å |
| --- | ---: | ---: | ---: | ---: |
| v1.0 | 0.1755 | 0.2784 | 25.53 | 0.3243 |
| Global scale | 0.1866 | 0.2714 | 25.53 | 0.3208 |
| Conditioned | 0.1875 | 0.2648 | 23.95 | 0.3079 |
| Mixed | 0.1884 | 0.2615 | 26.09 | 0.3118 |
| Quartic | 0.1683 | 0.2631 | 25.53 | 0.3006 |

The global scale recovered about half the amplitude-error reduction on this selected subset. Relative to the rescaled baseline, conditioning changed the amplitude error by −0.0066 Å [−0.0198, +0.0049] and the vector error by −0.0128 Å [−0.0254, −0.0022]. The quartic readout moved closer on average while reducing the mean starting RMS. Larger steps alone cannot explain all of these results.

The projected endpoint exceeded 0.25 Å on 79 of the 157 draws. Even with knowledge of the target, the **RMS cap alone** forces a mean amplitude error of at least 0.2059 Å. Retaining the v1 ray and also enforcing the peak cap raises the best achievable mean error to 0.2177 Å. This helps explain why a large absolute error can remain. It does not justify changing those limits without measuring the consequences. On the separate 17 aligned draws from prior misses, the global scale and conditioning gave similar amplitude errors of 0.2095 and 0.2126 Å. No global-scale start entered physical evaluation. [Labeled bounds and intervals](reports/labeled/shared.json) · [Per-draw fields and errors](reports/labeled/shared.csv) · [Prior misses](reports/physical-unsolved/shared.json)

### One-seed cost controls

| Method | Extra forces | Evaluated probe atoms | Below parent / 136 | Lower by over 1 meV/atom / 136 |
| --- | ---: | ---: | ---: | ---: |
| v1.0 | 0 | 0 | 106 | 89 |
| Estimated scalar | 0 | 0 | 107 | 89 |
| Mixed bank | 264 | 6,010 | 114 | 96 |
| Full learned model | 598 | 14,634 | 113 | 98 |
| Quartic v1 radius | 272 | 6,100 | 131 | 105 |

The untrained quartic readout used one signed pair per decoded ray. Despite the favorable start energies, its finite-ensemble RMS score against full archived fields changed by +0.0054 Å [−0.0113, +0.0218]. The mixed bank cut probe calls by 56% and nearly matched the learned model's start energies. [Probe counts](reports/sampling.csv) · [Quartic energies](reports/starts-quartic.json) · [Quartic full fields](reports/portfolio-quartic.json) · [Mixed energies](reports/starts-mixed.json) · [Estimated energies](reports/starts-estimated.json)

## Isolating the cost of live measurements

The [CPU timing run](reports/benchmark-cpu.json) used one thread on an AMD Ryzen Threadripper PRO 9955WX. It included selection, descriptor encoding, force probes and all solver calls for the same 34 validation parents, with model order rotated and input and export I/O excluded. Each arm used 1,088 velocity evaluations. CPU time and elapsed time agreed to within 1%.

| Sampler | Extra force geometries | Total seconds | Median seconds per four-draw parent | Total relative to v1 |
| --- | ---: | ---: | ---: | ---: |
| Shipped v1.0 | 0 | 93.14 | 2.42 | 1.00 |
| Fitted primary with no measurements | 0 | 92.68 | 2.33 | 1.00 |
| Estimated scalar | 0 | 93.27 | 2.30 | 1.00 |
| Mixed | 264 | 727.17 | 16.05 | 7.81 |
| Full conditioning | 598 | 1,788.22 | 42.88 | 19.20 |

The extra velocity layers had little timing impact relative to the native TACE gradients. These are proposal costs only. GPU and full physical costs are reported separately.

## Replication of the lower-cost controls

The same two exploratory controls also used study seeds 47 and 83. The table pools independent four-draw budgets on the same 34 parents. All comparisons keep the original paired noise. The RMS score compares the four-member portfolio with the full archive, so lower is better.

| Arm | Probe calls | Below parent / 408 | Lower by over 1 meV/atom / 408 | RMS score in Å |
| --- | ---: | ---: | ---: | ---: |
| v1.0 | 0 | 307 | 257 | 0.5881 |
| Learned model | 1,820 | 328 | 287 | 0.5756 |
| Mixed bank | 796 | 331 | 278 | 0.5755 |
| Quartic v1 radius | 816 | 394 | 318 | 0.5922 |

Compared with v1.0 the mixed bank improved the fraction of starts lower by over 1 meV/atom by 5.15 points [1.47, 9.07]. The quartic change was 14.95 points [8.33, 22.30]. Its soft direction agreed with v1.0 to less than 0.000002° at the 99th percentile. The mixed bank reduced the RMS score by 0.0126 Å [0.0030, 0.0228]. For the quartic control, the RMS score change of +0.0041 Å [−0.0124, +0.0203] was uncertain. [Mixed starts](reports/starts-mixed-all.json) · [Mixed fields](reports/portfolio-mixed-all.json) · [Quartic starts](reports/starts-quartic-all.json) · [Quartic fields](reports/portfolio-quartic-all.json)

## GPU sampling time

A [separate warmed benchmark](reports/benchmark-gpu.json) repeated the 34-parent comparison on one RTX 5090 with two host threads, the same four samples per parent and model order rotated across parents. Calls were synchronized before and after each model. The full bank added a mean of 0.653 seconds per four-draw parent [0.584, 0.725]. The measured GPU overhead was much smaller than the single-thread CPU overhead.

| Sampler | Total seconds | Median seconds per parent | Ratio of totals |
| --- | ---: | ---: | ---: |
| Shipped v1.0 | 10.62 | 0.254 | 1.00 |
| Fitted primary with no measurements | 10.26 | 0.266 | 0.97 |
| Estimated scalar | 10.45 | 0.267 | 0.98 |
| Mixed | 23.49 | 0.638 | 2.21 |
| Full conditioning | 32.83 | 0.945 | 3.09 |
| Quartic | 23.00 | 0.624 | 2.17 |

These are warm sampling measurements. They exclude model loading and file I/O. The [timing rows](reports/benchmark-gpu.csv) include a process-wide allocation peak with all six models resident. The evaluation cost tables use timings from the actual runs, which include proposal export and shared-device contention.

## Does the particular probe line matter?

An orthogonal change of basis inside an eigenspace preserves the physical ray by construction. A different ambient Gaussian field can pick a different physical ray. We repeated both coefficient diagnostics with three alternative fields alongside the locked primary field. For rank one, a change only swaps the two measured signs. We reused those measurements and changed higher-rank blocks only.

| Diagnostic | Parents | Views | v1.0 amplitude | Conditioned amplitude range | v1.0 direction | Conditioned direction range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent-only, all | 34 | 53 | 0.9308 | 0.9051–0.9064 | 0.6465 | 0.6465–0.6470 |
| Parent-only, affected | 14 | 24 | 0.9313 | 0.8672–0.8704 | 0.6453 | 0.6423–0.6435 |
| Archive, all | 34 | 56 | 0.9539 | 0.8882–0.8890 | 0.6613 | 0.6593–0.6604 |
| Archive, affected | 14 | 26 | 1.0090 | 0.8939–0.8960 | 0.6678 | 0.6639–0.6665 |

The aggregate scores were similar across these four fields. Individual views were more sensitive. The widest within-view amplitude ranges were 0.1105 on the parent-only view and 0.1013 on the archive view. The ranges summarize the four choices and carry no confidence level. This exploratory check used 318 additional CPU force evaluations on 10,788 evaluated atoms. It did not change the field, training, study budgets or sealed proposals. [Parent-only results](reports/coefficients/orientations-scheduled.json) · [Archive results](reports/coefficients/orientations-archive.json)
