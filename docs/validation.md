# What was checked

## Small regression from the original implementation

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m unittest discover -s tests -p test_pipeline.py -v
python -m unittest discover -s tests -v
```

[The pipeline regression](../tests/test_pipeline.py) uses one archived HoGa₂ saddle, mp-1256. Its four draws include a parent return, duplicate endpoints in different cells and two distinct strict minima. The [fixtures](../tests/fixtures/) come from the previous standalone sampler and independent physical validator. The fixtures stay fixed when production code changes.

- Check the selector, parent expansion, probabilities and checkpoint hashes. Compare source displacements, basis, coefficients and final displacements to CPU and CUDA references with absolute tolerance 2 × 10⁻⁶ and relative tolerance 10⁻⁵. Fractional coordinates have only the absolute tolerance. TACE-dependent sampler tests skip if weights are absent. CUDA tests require a visible device.
- Replay all four original trajectories (370 steps) from the archived data. Rebuild both force-cell results for each representative. The eight mesh minima agree to nine decimal places. Recompute qualification, grouping and full-grid Phonopy checks. This physical regression runs without TACE weights or CUDA.
- Check physical boundaries, changed digests, a blocked site budget, a stable-parent stop, output separation, replay integrity and retry behavior.

## Integration results

All 84 tests passed on the [pinned stack](../requirements.lock) with Python 3.12.16, CUDA 12.8 and an RTX 5090. The installed wheel reproduced the full four-draw CPU reference from outside the checkout. Both production fits reproduced their [original file digests](../models/SHA256SUMS).

| Fresh check | Observed result |
| --- | --- |
| Portfolio sampling, study seed 29, 13 validation parents | 52/52 parent cells, selections, draw seeds and proposed geometries matched the archived CUDA study exactly |
| [Archive score](evidence/archive-score.json) and [scheduled score](evidence/scheduled-score.json) | Both JSON files matched the previous implementation byte for byte, with 56 and 53 views over 34 parents |
| [Screened mp-1256 validation](evidence/validation-mp-1256.json) | 377 daughter BFGS steps, three strict draws, two distinct strict matches to the archive |
| [Raw POSCAR to daughters](example/report.json) | 262 daughter steps, three strict draws, two distinct strict structures. The lower-energy changes were −0.894 and −1.795 meV/atom |
| [Recursive ZIP](evidence/recursive.json) and [second merged release](evidence/recursive-2e992f395f43cb1b.json) | All training and validation mappings checked for 706 and 592 training pairs respectively, with 53 validation pairs each. Test rows used for metadata only |

Raw runs start by recomputing the parent. Fused float32 force evaluations can vary slightly between launches, even in the previous implementation. The fresh screened run chose the equivalent 24-site representative in place of the archived 12-site representative because residual forces changed. Replay of the same evidence and comparison of independently relaxed structures answer different questions. Compare new calculations by matched structures, physical decisions and tolerances. Exact trajectory hashes are appropriate only for fixed evidence.

## Historical physical study

The previous workers evaluated four proposals per parent on 13 validation parents with multiple verified daughters. The integration reran the sampling for all 13 and the physical calculation for mp-1256. The table below reports the **archived** physical study with seed 29.

| Joint flow with | Strict draws / 52 | Distinct strict | Parents with ≥ 1 strict | Parents with ≥ 2 strict | Steps | Nominal atom calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portfolio | 30 | 22 | 11 | 6 | 6,467 | 12,383,074 |
| Deterministic selection | 32 | 21 | 11 | 7 | 7,601 | 23,332,320 |

Portfolio additionally qualified one tolerance-only structure, bringing its total to 23 distinct groups from 31 qualifying draws. The [paired comparison](evidence/decision.json) gives an estimated strict difference of +0.077 per parent with a 95% interval of −0.387 to +0.538. The small cohort and single seed leave the relative yield uncertain. The nominal work metric counts atoms per force call and does not measure elapsed time.

Inspect [all strategies](evidence/totals.csv), [per-family outcomes](evidence/families.csv), [attempts](evidence/attempts.csv), [phonons](evidence/phonons.csv), [coefficient diagnostics](evidence/coefficients.csv) and the [archived deployment check](evidence/deployment.json). No test-set performance was evaluated.

## Limits

- Uniform grids can miss long-wavelength and incommensurate instabilities. In an [extra near-Γ check](evidence/offgrid.json), 11 of 22 Portfolio and 16 of 21 deterministic strict representatives stayed nonnegative at all extra fractional probes. None crossed the −0.10 THz floor.
- The method holds the lattice fixed. It omits variable-cell stress relaxation, non-analytical polar corrections, finite-temperature free energies and first-principles confirmation.
- The fitted policy reflects historical attempted actions. The mode catalog and site cap constrain what can be generated. Neither a large sample count nor a qualified parent guarantees a daughter.
- Dense spectra, force calls and stored evidence grow rapidly with supercell size. A smaller site cap changes the search distribution. Treat an interrupted or inconclusive measurement as unresolved.
