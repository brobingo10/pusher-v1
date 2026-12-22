# LowK implementation and regression

The v1.2 sampler implements Worker 10's LowK arm with the original [v1.0 selector](../pusher_model/weights/pusher-selector.json), SHA-256 `78d3d18a3f3e0fcbbbc78baa077c40dd6fecf872563f9eb5fa83d2a2768a3ae2`. The learned selector used training data from `6345bb63e6f7f31c`. No displacement network is evaluated. Run metadata records a null flow digest and each proposal reports zero network evaluations. Physical measurements use the pinned TACE-OAM-L calculator.

## From a parent to a proposal

1. [Screen](../pusher/physics.py) the parent at fixed lattice, or import a qualified screen bound to the v1 protocol. The parent must have a retained frequency below −0.10 THz on both 32³ meshes. The 3³ force constants supply the original 8³ catalog and interpolation for compatible supplemental periods.
2. Build the complete v1.0 [Portfolio schedule](../pusher_selector/schedule.py) before doing any replacements. Use four draws, `--max-sites 48`, temperature 1 and diversity 1 for the registered budget. The current generation default is [parent dependent](cli.md#supercell-budget). The deterministic first draw remains when feasible. Portfolio history uses the original selections and no physical outcomes.
3. For each draw, keep its integer generation matrix H, expanded lattice AH, ordered sites and *k* selected eigenspaces. [LowK](../pusher/lowk.py) ranks **all** catalog eigenspaces with qᵀH integral by increasing signed frequency and then catalog ID. Retain the lowest *k*. A degenerate eigenspace or conjugate pair occupies one slot. Modes shared with Portfolio stay in their original slots. Fill the other slots from the ranked list. This preserves the original coupling of random directions even when the ranked order differs.
4. Lift each real standing-wave basis into the exact original cell, even when the replacement set admits a smaller period. The output records the original `v1_ids`, ranked `top_k`, number `compatible` and slot-ordered `selection.mode_ids`. The length of each ID list is *k*.
5. Use a single NumPy generator and a single Torch generator on the selected device, initialized from the same effective seed. Across all draws, sample unit-RMS real directions in the mass bases, Gaussian amplitudes with standard deviation 0.05/√k Å, and body-frame isotropic noise at 0.01 Å RMS. Remove the mass-weighted translation. This reuses the [original random source](../pusher_model/flow_matching.py) without encoding the crystal.
6. Run the fixed projection on CPU in float32. Form Q by reduced QR of DB where D repeats the square root of each site mass and each rank-r Cartesian block of B has Frobenius norm √(Nr) for N sites. For source x take v = D⁻¹QQᵀDx. The final field is the mass-centered sum of 0.10 v/RMS(v) and (3/4)⁸(x − v). RMS is the Cartesian norm divided by √N. The **soft** component has RMS 0.10 Å. The retained transverse component can make `total_rms` slightly different. Check against a separate double-precision least-squares projection with maximum error below 2 × 10⁻⁶ Å.

With `--parent-id`, [the effective seed](../pusher/validation.py) is the integer represented by the first 15 hex digits of SHA-256 over compact JSON such as `[29,"mp-1226757","validation-generation"]`. For this case it is `774051895913100365`. Use the root ID from the study. Paths and filenames never change the stream. With no ID, the seed is used directly.

## From a proposal to a strict result

- Start each daughter from the unrounded displaced coordinates at its generation lattice. Relax positions and all strains simultaneously using ASE BFGS and FrechetCellFilter with exponential factor N, no masks and zero pressure. The [disjoint TACE batches](../pusher/disjoint.py) keep up to 16 separate optimizers and independent seed-zero matrix-log norm estimators. Each trajectory can resume from stored observations.
- Allow at most 300 updates. Both the final observation and a wrapped rebuild must have maximum site force ≤ 0.0005 eV/Å and maximum absolute principal stress ≤ 0.01 GPa. The [cell protocol](../pusher/variable.py) has SHA-256 `d2001970f1822ddad36b136ebd2bc0321895b41e70975e1479b8deca1ccf9143`.
- Require lower energy than the corresponding undisplaced expanded parent. [Exclude parent matches](../pusher/evaluation.py) in the original cell, then check for a smaller equivalent cell as described below. Count each group once.
- Compute signed ±0.01 Å forces on every site and axis of the 3³ force cell. Each batch holds up to 16 displacement graphs within a budget of 896 sites, or one larger graph. Finish the 3³ measurement before collecting any 4³ forces. Skip 4³ only if the [v1 qualification rules](architecture.md#5-test-harmonic-stability) already exclude the representative. Every possible pass receives the full two-cell checks. Independently replay stored trajectories and harmonic decisions. An ambiguous direct translation assignment is inconclusive.
- Require qualification **and** four nonnegative minima for a strict daughter. Array order is (3³,16³), (3³,32³), (4³,16³), (4³,32³). The [extra checks](../pusher/qscan.py) are a separate sensitivity analysis. Fixed screening and harmonic force cells at the relaxed lattice are distinct from variable-cell daughter optimization.

### Primitive-cell verification

This step runs after convergence and before grouping in new variable-cell evaluations, including flow. Parent screening, the generation lattice, BFGS and fixed-cell evaluations are unchanged. The [reduction protocol](../pusher/reduction.py) has its own digest in `evaluation/inputs.json`. Older evaluations without that digest retain their force-first grouping and original cells.

1. Ask spglib for primitive cells with `no_idealize=True` at 0.00001, 0.0001 and 0.001 Å. Try the distinct smaller sizes in ascending order. Each trial must recover the original column lattice as A = B H with integer H, positive determinant equal to the site-count ratio and absolute lattice error at most 10⁻⁸ Å. Rebuild the entire supercell. Require a unique, species-preserving periodic match for every site within 0.0005 Å. Recheck parent exclusion on this expansion.
2. Recompute energy, forces and tensile stress on the wrapped primitive geometry with the same calculator. Apply both original convergence limits and require a lower energy per atom than the expanded parent. The absolute energy difference from the original endpoint must be ≤ 0.00001 eV/atom. Each mapped force vector must agree within 0.0005 eV/Å and the stress difference must have spectral norm ≤ 0.005 GPa. A failed trial leaves larger periods eligible. If none pass, use the untouched endpoint.
3. Group equivalent endpoints [across supercells](#cross-supercell-matching). Select the representative that requires the fewest atom evaluations for both force cells.
4. For each requested force cell k, give Phonopy the matrix kH. This retains the full original force lattice kA, including for skew cells. For N original sites and n verified sites, the signed displacement count per force cell falls from 6N to 6n while each calculation still contains k³N atoms. Nominal work includes the force cells actually collected and the extra primitive single points, even for rejected trials.
5. Unfold each original m³ grid into det(H) shifted grids in primitive coordinates. For a row wavevector q, sample all points with m q H integral. This preserves the original mode count, including folded branches, and excludes just three translations at Γ. The same mapping applies to direct replay and extra probes. The thresholds and strict decision above are unchanged.

The original `relaxed.json` and `trajectory.npz` remain the source for optimizer replay. Each candidate's `reduction.json` records the mapping, deviations and single-point observations. CPU verification reconstructs the trials and repeats the checks with these stored observations. Exports and phonon evidence use the selected structure. In `report.json`, `period_sites` is the smallest geometrically matched period and `verification_sites` is the selected size after all checks.

### Cross-supercell matching

The [matcher](../pusher/deduplication.py) compares converged, lower-energy, nonparent candidates within one parent before any phonon results are available. It uses the verification geometry selected above. A comparison motif can identify a repeated structure across different supercell sizes or bases, including two sizes with no integer ratio. It never becomes an input to the calculator or an export.

- Ask spglib for an unidealized comparison period at 0.005 Å, half the signed displacement amplitude. Require the same integer lattice and species-preserving bijection as for reduction. Limit reconstruction errors to 0.0025 Å at every site and 0.00125 Å RMS. Otherwise compare the full verification cell. Keep any smaller period that failed a physical check excluded, even if another trial succeeded.
- Compare energy per atom within 0.00001 eV and volume per atom within 0.1%. Align equal-size, equal-composition motifs with pymatgen, permitting a basis and origin change, with no scaling or further period search. Require each principal stretch and its reciprocal to be at most 1.001. The aligned displacements must have RMS ≤ 0.002 Å. The maximum displacement plus both peak reconstruction errors must be ≤ 0.005 Å. These are numerical equivalence tolerances. Distinct distortions below them or differences in finite-size phonon convergence can still affect a decision.
- Sort by nominal phonon atom evaluations, then maximum force, maximum principal stress magnitude and draw number. With n verified sites and N original sites, two baselines and all signed displacements cost 2n + 546nN. Add a candidate to the first group where it matches **every** member. This prevents a chain of individually small changes from hiding a larger distortion.
- The `deduplication` fields in the report record motif sizes, residuals, workloads and the first failed check for each pair. CPU replay recomputes these fields and group membership. The `deduplication_protocol` digest in `evaluation/inputs.json` selects this policy. Reduction-only archives retain their same-size matcher and smallest-site ranking. Original v1.2 archives keep their force-first representative selection.

See the [paired 115-parent benchmark](cell-benchmark.md) and [matching tests](../tests/test_deduplication.py).

The [CPU regressions](../tests/test_reduction.py) cover a retained period doubling, non-diagonal cells, failed single points, grouping, both force paths and replay. In a paired TACE check on a six-site HoGa₂ endpoint, reduction to three sites kept the 162- and 384-site force cells and the instability decision. On a deliberately doubled nine-site strict HoGa₂ daughter, both 18- and 9-site calculations passed. Their four minima differed by at most 0.00018 THz. These checks illustrate individual cases. The historical benchmark below predates reduction.

## What was verified

```bash
python -m unittest tests.test_lowk -v
pusher sample tests/fixtures/lowk/mp-1226757 --device cuda:0 \
    --parent-id mp-1226757 --seed 29 --max-sites 48 --out results/lowk-regression
```

The [bundled regression](../tests/test_lowk.py) contains one validation parent, independent CPU and CUDA source references, four trajectories and the original grouping. CPU reference draws were generated using Worker 10's original code against v1.0. CUDA draws came from its frozen validation ledger. The tests also cover a nonminimal generation cell, ties, shared slots, strict-only results and interrupted optimizer replay.

The [integration evidence](lowk/validation.json) covers all three archived validation parents. The source ledger SHA-256 is `53e19302041776ab411536915bae8603bae1e6b34d34209b7856bfe19e3cb05e`. Each of the 12 LowK CUDA draws matched every archived field, including frequencies, source noise, signed amplitudes, projected displacements, fractional coordinates and hashes. The package adds a CIF filename.

| Validation parent | Exact draws | Archived updates replayed | Distinct candidate groups |
| --- | ---: | ---: | ---: |
| mp-1518884 | 4 | 301 | 1 |
| mp-1226757 | 4 | 653 | 2 |
| mp-1219265 | 4 | 982 | 4 |

All seven groups and the nonconverged attempt matched. The validation archive contains LowK trajectories and grouping plans. Its completed phonon record belongs to the VC arm. Rebuilding that shared verification case reproduced all four minima exactly and the inconclusive decision. Independent direct solves differed by at most 6.67 × 10⁻¹⁴ THz.

A fresh LowK run on mp-1518884 matched all four archived relaxed structures, step counts and group membership. The largest difference in energy change was 0.000763 meV/atom. The representative failed the force-cell agreement criterion despite positive finite-grid minima. Fresh fused float32 evaluations depend on GPU and batch composition. Worker 10 batched across several methods and parents, while the CLI batches only the requested parent. Use exact comparisons for recorded evidence and structural comparisons for fresh relaxations.

The [HoGa₂ example](lowk/example/report.json) starts from a raw POSCAR. Its [plan](lowk/example/plan.json), [draws](lowk/example/draws.json) and strict exports are included for inspection. Daughters 001, 003 and 004 had minima of 0.00306, 0.00860 and 0.00645 THz, respectively, on the [additional probes](lowk/example/extra-q.json). These are finite samples. Running `verify` requires the full local run with signed forces.

The [historical benchmark](variable-cell/benchmark.md) is a separate assessment. No held-out records were used in the LowK regression or to fit or tune a model.
