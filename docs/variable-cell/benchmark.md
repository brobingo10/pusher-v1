# Pusher v1.1 variable-cell benchmark

**Retraining did not demonstrate a statistically meaningful gain in distinct dynamically stable minima per unit of computation.** On 115 paired test parents, v1.1 used 31.4% fewer atom evaluations than v1.0 and found 26.7% fewer strict minima. Its estimated efficiency rose by 6.9%, with a multiplicity-adjusted interval from 0.83× to 1.37× the v1.0 rate. Both random comparisons were also inconclusive. These data support keeping the variable-cell refit available as an option. They do not establish superiority or equivalence.

**Partial test, 16 December 2026.** Training and model verification are complete. The benchmark closed early at the requested cutoff. All 3,376 primary relaxation attempts were processed. Independent phonon verification was complete for 934 of 1,642 unique representatives across the full queue. The analysis uses the longest consecutive set of fully verified parents in the prespecified order, 115 of 211 eligible parents (54.5%). The other 96 contribute neither costs nor outcomes to these estimates. Using this rule avoids selecting individual cases by completion speed. The estimates remain exploratory.

## What changed

Both models were retrained on the frozen variable-cell release `d555a692e64e14af`. The Joint Coefficient Flow used all 855 training pairs from 669 conditioning parents, with 1,453 basis views. It predicts internal displacements. The subsequent relaxation optimizes the lattice. The TACE-OAM-L encoder and potential stayed frozen.

The four Learned Portfolio heads used observed outcomes where applicable. We mapped 1,104 one-hop restart actions and 827 staged transfers, kept the two regimes separate and used 564 mapped displacements for relative power. Unobserved choices received no labels. Only two of 19 restart mode comparison groups had differing outcomes, limiting the evidence available for ranking modes.

The split audit verified 60 indexed hashes and all 16,384 registry assignments, including eight reserved roots. Roots, related descendants and reduced formulas stayed together. Hyperparameter selection used five training-only formula folds. The 36 validation and 30 test pairs were excluded from fitting. Proposals used parent information alone and were frozen before outcome assessment. Fresh runs of the packaged trainers reproduced both checkpoint files byte for byte. External foundation-model pretraining overlap is unknown.

## Matched test

Of 222 stationary test saddles, five lacked usable modes and six exceeded the 48-site limit. Eligibility did not require a previously successful daughter. Parents were ordered by SHA-256 of `vc10/29/` followed by the root ID. Seed 29 gave four draws per parent per method, including repeated choices. The reported subset contains 1,840 attempts.

- **VC** uses both refitted models with the v1.0 sampling policy and first-draw anchor.
- **V1** uses both original v1.0 models.
- **LowK** uses random perturbations in the k lowest-frequency mode slots in each original V1 cell, matching its k. This comparison retains V1 cell selection.
- **Low1** uses a random perturbation in the single lowest-frequency feasible eigenspace in its smallest cell. It uses no fitted selector. Both random methods use 0.10 Å soft RMS.

Every method started from atomic perturbations and used the same zero-pressure variable-cell BFGS relaxation, all strains free, with the same float32 TACE-OAM-L potential, TF32 disabled and at most 300 updates. Force and principal stress limits of 0.0005 eV/Å and 0.01 GPa had to hold both at the endpoint and after rebuilding. We required lower energy than the corresponding expanded parent and excluded matches to the parent.

We grouped candidates separately within each parent and method using bidirectional unscaled structure matching. Each distinct representative earned at most one credit. A **strict minimum** passed the harmonic checks and had nonnegative minimum frequencies on all four combinations of 3³ and 4³ force cells with 16³ and 32³ wavevector meshes, using signed ±0.01 Å displacements. Independent replay covered 1,800 unique trajectories and 928 unique physical representatives for 938 charged groups. One trajectory required a numerical replay recheck under the unchanged threshold. The largest absolute frequency replay discrepancy was 3.8 × 10⁻¹² THz.

## Results for the first 115 fully verified parents

Each method had 460 attempts. Coverage counts parents with at least one strict result. The primary rate divides total distinct strict minima by total atom evaluations in millions.

| Method | Strict minima | Coverage | Parents with ≥2 | Groups checked | Atom evaluations | Calls | Primary rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.1 (VC) | 77 | 51 | 21 | 244 | 66,248,754 | 123,908 | **1.162** |
| v1.0 (V1) | 105 | 55 | 30 | 279 | 96,607,636 | 149,827 | 1.087 |
| Random LowK | 108 | 58 | 27 | 278 | 94,377,642 | 149,331 | 1.144 |
| Random Low1 | 38 | 35 | 2 | 137 | 39,129,829 | 98,898 | 0.971 |

| v1.1 relative to | Rate ratio | Ordinary 95% interval | Family-adjusted interval | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| v1.0 | 1.069 | 0.871–1.307 | 0.833–1.372 | 1.000 |
| Random LowK | 1.016 | 0.829–1.242 | 0.789–1.300 | 1.000 |
| Random Low1 | 1.197 | 0.878–1.658 | 0.823–1.792 | 0.765 |

We resampled matched parents 50,000 times, keeping all four methods, their draws and costs together. The prespecified criterion required the lower Bonferroni-adjusted percentile bound to exceed 1 (98⅓% per comparison for 95% family coverage). All three intervals include 1. The supplementary two-sided randomization checks exchanged entire portfolios and costs within parents 100,000 times. Independent computation from paired counts reproduced all primary estimates, intervals and p-values.

At a fixed four draws, v1.1 found more minima than v1.0 on 12 parents, tied on 74 and found fewer on 29. The mean difference was −0.243 minima per parent (unadjusted paired 95% interval −0.400 to −0.096). Of their combined 141 distinct minima, 41 matched across methods, 36 were exclusive to v1.1 and 64 exclusive to v1.0. Doubling matching tolerances gave 77, 104, 107 and 38 strict minima in table order.

## How cost affects the decision

Each method pays for its own references, relaxation, rebuilds and full representative phonons even when physically identical inputs were computed once. A representative with N sites costs 2N + 546N² atom evaluations for phonons. The primary metric starts at screened parents and excludes training, proposal generation, common parent screening and CPU diagnostics.

Phonons accounted for 95.6–97.8% of atom evaluations. The refit sent fewer and smaller representatives to phonon verification, averaging 18.5 sites against 21.5 for v1.0. It also generated more duplicate candidates, 152 against 103. These differences explain how the refit saved work while losing yield.

- At the smaller realized atom budget for each comparison, 20,000 common random parent orders gave mean counts of 77 versus 71.3 for v1.0, 77 versus 75.1 for LowK and 45.1 versus 38 for Low1. The schedules stopped before an unaffordable four-draw portfolio. These means describe scheduling variation.
- Adding an estimated 5,043,277 atom evaluations per method for parent screening gave rates of 1.080, 1.033, 1.086 and 0.860 in table order. LowK then narrowly led v1.1.
- Per 100,000 model calls the yields were 62.1, 70.1, 72.3 and 38.4. Per attributed worker-hour they were 30.1, 27.5, 29.2 and 24.7. Timings depend on batching and hardware. They exclude separate CPU checks.

## Denser phonon checks and limitations

The first 110 parents had additional paired wavevector checks, including a denser 64³ mesh and off-grid probes. Among primary strict minima on those same 110 parents, **41/74** for v1.1, **46/99** for v1.0, **51/102** for LowK and **17/36** for Low1 also had no negative frequencies on these probes. The corresponding rates per million atom evaluations were 0.656, 0.514, 0.588 and 0.464. The v1.1/v1.0 ratio was 1.277 (ordinary 95% interval 0.972–1.665). All three denser-check comparisons remained inconclusive.

These are finite harmonic tests under TACE-OAM-L. Additional probes exposed negative frequencies in many primary hits. Independent physical validation is warranted before treating any candidate as stable throughout the Brillouin zone or under DFT. The partial run used one seed and did not complete separate component swaps, an alternative sampling policy or unperturbed controls. It cannot attribute the change to either refitted component alone.

## Recheck the primary result

![Paired efficiency estimates and uncertainty](efficiency.png)

Run `python docs/variable-cell/reanalyze.py` from the repository root with NumPy installed. The script reads the [paired counts](portfolios.csv) without material identifiers and recomputes the [primary summary](summary.json). The [standalone analysis](reanalyze.py) uses the same seeds as the study. Keep all test outcomes out of model fitting. See the [model card and training instructions](../variable-cell.md).
