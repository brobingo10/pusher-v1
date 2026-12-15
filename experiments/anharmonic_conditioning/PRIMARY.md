# Primary experiment on 34 labeled validation parents

**The extra measurements improved the starts, with no demonstrated gain in stable daughters.** With four Portfolio proposals per parent, the conditioned model found 43 distinct strict minima and v1.0 found 44. The paired difference was −0.029 minima per parent, with a 95% formula-bootstrap interval of [−0.118, +0.059]. The direction of so small a difference should carry little weight.

This is the prespecified study seed 29 with training seed 13. All 34 formulas are distinct. We used the shipped v1.0 weights and fresh evaluations for both arms. Each pair had the same parent, cell, mode selection, basis and random source. Every start was sealed before its evaluation. The only phonon measurements on generated structures were made after final relaxation. [Plan](PROTOCOL.md) · [Methods](METHODS.md) · [Paired analysis](reports/physical-s29/comparison.json)

## What reached a minimum

| Outcome | v1.0 | Conditioned |
| --- | ---: | ---: |
| Draws | 136 | 136 |
| Start lower than the parent by over 1 meV/atom | 89 | 98 |
| Failed to converge in 300 steps | 12 | 16 |
| Returned to the parent | 1 | 1 |
| Distinct lower, nonparent candidates checked | 96 | 91 |
| Real-space instability | 40 | 38 |
| Real-space conflict | 8 | 6 |
| Inconclusive | 2 | 2 |
| Qualified including tolerance-only groups | 46 | 45 |
| Tolerance-only groups | 2 | 2 |
| **Distinct strict minima** | **44** | **43** |
| Draws in strict groups, including duplicates | 62 | 62 |
| Parents with at least one strict minimum | 25 | 25 |
| Parents with at least two strict minima | 13 | 13 |
| Strict minima matching the archive | 26 | 26 |
| Strict minima absent from that parent's archive | 18 | 17 |

Structure matching paired 41 strict minima between the two arms. The conditioned arm added two and missed three relative to v1.0. Both arms solved the same 25 parents. Aggregating matched draws, 59 went to the same strict group, two reached different strict groups, one gained strict status, one lost it and 73 were non-strict on both sides. The independent full-grid replay agreed to within 2.5 × 10⁻¹² THz for every strict representative. [Draws](reports/physical-s29/attempts.csv) · [Groups](reports/physical-s29/representatives.csv) · [Transitions](reports/physical-s29/transitions.csv)

### All three parents where distinct counts changed

- **Rb₃YBr₆, mp-1114104, 1 → 2.** On draw 2 a 6.77° change in soft direction and a 0.0052 Å RMS increase accompanied a switch from a real-space instability to a strict 20-site group. The lowest retained mesh frequency was +0.0236 THz. A supplementary off-grid point gave −0.0056 THz.
- **EuTmO₃, mp-1184353, 4 → 3.** Draw 0 started 8.51 meV/atom lower in the conditioned arm but relaxed to an unstable endpoint 52.57 meV/atom higher than its paired v1 endpoint. Draw 3 reached different strict minima in the two arms. Only two of the final strict groups matched between arms.
- **BaCaMnSnO₆, mp-1518884, 2 → 1.** Draw 3 remained strict in both arms. It became a duplicate of another strict group under conditioning. This is why strict draws alone overstate discovery.

Draws and representatives are zero-based. [Structure catalog](reports/physical-s29/catalog.csv)

## Did the displacements get closer?

The 56 matched draws on 25 parents that reached the same strict group with site-aligned endpoints within 0.02 Å RMS give a common geometric reference. Both starts were compared to the average of the two aligned endpoints. The table averages over draws within parent and then over parents. Intervals describe the paired change.

| Error against the common daughter | v1.0 | Conditioned | Change [95% interval] |
| --- | ---: | ---: | ---: |
| Soft RMS amplitude, Å | 0.2887 | 0.2729 | −0.0157 [−0.0323, −0.0024] |
| Soft angle, degrees | 27.64 | 25.83 | −1.82 [−4.14, +0.67] |
| Soft vector RMS, Å | 0.3381 | 0.3208 | −0.0173 [−0.0328, −0.0049] |
| Full RMS amplitude, Å | 0.4084 | 0.3902 | −0.0182 [−0.0370, −0.0014] |
| Full angle, degrees | 46.28 | 44.70 | −1.59 [−3.69, +0.64] |

These comparisons condition on both methods' success. They support an amplitude effect within common basins. They cannot establish how often either method visits a basin. The mean projected daughter RMS here was 0.433 Å, above the retained v1 soft limit of 0.25 Å. A start can approach its cap and still undershoot the daughter.

Across **all** attempts the initial-to-final distance fell from 0.700 to 0.674 Å. The total path length changed from 2.065 to 2.033 Å, with an interval of [−0.136, +0.045] Å for the difference. Mean BFGS steps rose from 118.74 to 120.70, Δ +1.96 [−2.75, +6.76]. Being closer in endpoint distance did not reliably save optimizer work. [Path summary](reports/physical-s29/paths.json) · [Per-draw motion](reports/physical-s29/paths.csv)

## What the measurements cost

Both arms used 132 parent encodings and 1,088 velocity evaluations. The learned variant measured 299 signed pairs, or 4.40 extra force geometries per draw on average. All force traces matched the nominal total with no retries. The reference energy in the expanded parent, initial forces, all BFGS updates and rebuilt endpoint are charged on every draw.

| Total work over all 34 parents | v1.0 | Conditioned |
| --- | ---: | ---: |
| Probe geometries | 0 | 598 |
| Evaluated probe atoms | 0 | 14,634 |
| BFGS steps | 16,149 | 16,415 |
| Relaxation and reference evaluations | 16,557 | 16,823 |
| Final force-cell evaluations | 25,392 | 25,166 |
| **All force evaluations** | **41,949** | **42,587** |
| Evaluated atoms | 34,512,061 | 35,705,819 |

The conditioned arm paid 598 probes and 266 additional relaxation evaluations and saved 226 endpoint evaluations. Fewer representatives did not guarantee lower cost. Actual supercell sizes mattered. For example, a shared Rb₆C₅ minimum was checked in a 22-site generation cell for v1 and a 44-site cell for the conditioned arm. Each representative was selected before measuring its final frequencies by the original residual-force rule.

| Cost per distinct strict minimum | v1.0 | Conditioned | Cost ratio [95% interval] |
| --- | ---: | ---: | ---: |
| Probes plus relaxation, force evaluations | 376.3 | 405.1 | 1.077 [0.989, 1.179] |
| **All force evaluations** | **953.4** | **990.4** | **1.039 [0.939, 1.132]** |
| **All evaluated atoms** | **784,365** | **830,368** | **1.059 [0.903, 1.212]** |
| Summed stage seconds | 316.2 | 315.4 | 0.998 [0.849, 1.149] |

Final force cells accounted for 98.8% of evaluated atoms in each arm. The summed times include overlapped CPU and GPU work and are sensitive to load on the two shared devices. There is no evidence of a time saving. On the separate warm GPU benchmark the generator alone took 10.62 versus 32.83 seconds for 136 proposals. [Per-parent costs](reports/physical-s29/parents.csv) · [Warm timings](reports/benchmark-gpu.json)

## How much the endpoint definition matters

All primary strict groups met v1 qualification and had nonnegative retained minima on the four standard grids. A supplementary audit reused the signed forces to examine additional reciprocal-space points. It took 75.7 and 82.1 summed CPU-stage seconds and **zero additional force evaluations**.

| Additional endpoint check on the strict groups | v1.0 | Conditioned |
| --- | ---: | ---: |
| At least one negative in either force cell | 21 | 19 |
| Negative in both force cells | 8 | 7 |
| Below −0.10 THz anywhere sampled | 0 | 0 |
| Nonnegative on all additional points | 23 | 24 |
| Parents with an all-nonnegative representative | 16 | 15 |
| Force evaluations per all-nonnegative representative | 1,824 | 1,774 |

Every flagged group had a negative near Γ. Neither arm showed a negative on the 512 scrambled Sobol points. The worst additional frequencies were −0.0843 and −0.0845 THz. Counting only all-nonnegative representatives gives a yield difference of +0.029 per parent [−0.147, +0.206] and a cost ratio of 0.973 [0.763, 1.242]. This secondary criterion also leaves the comparison unresolved. A finite grid under TACE cannot prove continuous-zone or first-principles stability. [Audit](reports/physical-s29/offgrid.json) · [Individual minima and wavevectors](reports/physical-s29/offgrid.csv)

A [post hoc mode check](reports/physical-s29/character.csv) projected the lowest eigenvectors at each flagged representative’s worst additional point onto the three mass-weighted rigid translations. In all 40 cases at least 99.87% of the squared norm lay in this subspace, consistent with long-wavelength acoustic motion. At that same wavevector four v1 cases and three conditioned cases were negative in **both** force cells. These nonzero wavevectors must still count. The projection alone cannot resolve a physical instability versus finite-cell or numerical error. [Summary](reports/physical-s29/character.json)

## Historical v1.0 check

The published 13-parent multiple-label subset used exactly the same mode IDs, cells and site counts on all 52 draws as the fresh seed-29 v1 control. Strict draw status agreed on every draw. Published and fresh v1.0 both had 30 strict draws on 11 parents. The published distinct count was 22, compared with 23 in the fresh control and 22 in the fresh conditioned run.

The difference in v1.0 came from Rb₆C₅ draw 3. In the published run it joined the 11-site group at −25.659 meV/atom. Here it reached a separate 33-site group at −24.908 meV/atom. The exercise shows sensitivity to a fresh relaxation, even if each saved trajectory replays correctly. We kept the fresh matched baseline for every comparison. [Historical comparison](reports/physical-s29/history.json) · [Draw-level replay comparison](reports/physical-s29/history.csv) · [Published validation](../../docs/validation.md)
