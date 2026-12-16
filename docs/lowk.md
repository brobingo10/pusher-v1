# LowK implementation and regression

The v1.2 sampler implements Worker 10's LowK arm with the original [v1.0 selector](../pusher_model/weights/pusher-selector.json), SHA-256 `78d3d18a3f3e0fcbbbc78baa077c40dd6fecf872563f9eb5fa83d2a2768a3ae2`. The learned selector used training data from `6345bb63e6f7f31c`. No displacement network is evaluated. Run metadata records a null flow digest and each proposal reports zero network evaluations. Physical measurements use the pinned TACE-OAM-L calculator.

## From a parent to a proposal

1. [Screen](../pusher/physics.py) the parent at fixed lattice, or import a qualified screen bound to the v1 protocol. The parent must have a retained frequency below −0.10 THz on both 32³ meshes. The 3³ force constants supply the original 8³ catalog and interpolation for compatible supplemental periods.
2. Build the complete v1.0 [Portfolio schedule](../pusher_selector/schedule.py) before doing any replacements. Four draws, at most 48 sites, temperature 1 and diversity 1 reproduce the registered budget. The deterministic first draw remains when feasible. Portfolio history uses the original selections and no physical outcomes.
3. For each draw, keep its integer generation matrix H, expanded lattice AH, ordered sites and *k* selected eigenspaces. [LowK](../pusher/lowk.py) ranks **all** catalog eigenspaces with qᵀH integral by increasing signed frequency and then catalog ID. Retain the lowest *k*. A degenerate eigenspace or conjugate pair occupies one slot. Modes shared with Portfolio stay in their original slots. Fill the other slots from the ranked list. This preserves the original coupling of random directions even when the ranked order differs.
4. Lift each real standing-wave basis into the exact original cell, even when the replacement set admits a smaller period. The output records the original `v1_ids`, ranked `top_k`, number `compatible` and slot-ordered `selection.mode_ids`. The length of each ID list is *k*.
5. Use a single NumPy generator and a single Torch generator on the selected device, initialized from the same effective seed. Across all draws, sample unit-RMS real directions in the mass bases, Gaussian amplitudes with standard deviation 0.05/√k Å, and body-frame isotropic noise at 0.01 Å RMS. Remove the mass-weighted translation. This reuses the [original random source](../pusher_model/flow_matching.py) without encoding the crystal.
6. Run the fixed projection on CPU in float32. Form Q by reduced QR of DB where D repeats the square root of each site mass and each rank-r Cartesian block of B has Frobenius norm √(Nr) for N sites. For source x take v = D⁻¹QQᵀDx. The final field is the mass-centered sum of 0.10 v/RMS(v) and (3/4)⁸(x − v). RMS is the Cartesian norm divided by √N. The **soft** component has RMS 0.10 Å. The retained transverse component can make `total_rms` slightly different. Check against a separate double-precision least-squares projection with maximum error below 2 × 10⁻⁶ Å.

With `--parent-id`, [the effective seed](../pusher/validation.py) is the integer represented by the first 15 hex digits of SHA-256 over compact JSON such as `[29,"mp-1226757","validation-generation"]`. For this case it is `774051895913100365`. Use the root ID from the study. Paths and filenames never change the stream. With no ID, the seed is used directly.

## From a proposal to a strict result

- Start each daughter from the unrounded displaced coordinates at its generation lattice. Relax positions and all strains simultaneously using ASE BFGS and FrechetCellFilter with exponential factor N, no masks and zero pressure. The [disjoint TACE batches](../pusher/disjoint.py) keep up to 16 separate optimizers and independent seed-zero matrix-log norm estimators. Each trajectory can resume from stored observations.
- Allow at most 300 updates. Both the final observation and a wrapped rebuild must have maximum site force ≤ 0.0005 eV/Å and maximum absolute principal stress ≤ 0.01 GPa. The [cell protocol](../pusher/variable.py) has SHA-256 `d2001970f1822ddad36b136ebd2bc0321895b41e70975e1479b8deca1ccf9143`.
- Require lower energy than the corresponding undisplaced expanded parent. [Exclude parent matches and group candidates](../pusher/evaluation.py) in ascending residual-force order. Use element-aware unscaled matching in either direction. Group matching allows primitive reduction and supercells with ltol 0.02, stol 0.05 and angle tolerance 1°. Count each group once.
- For every representative compute signed ±0.01 Å forces on every site and axis in both 3³ and 4³ force cells. Each batch holds up to 16 displacement graphs within a budget of 896 sites, or one larger graph. Independently replay stored trajectories and harmonic decisions. Retain the [v1 qualification and agreement rules](architecture.md#5-test-harmonic-stability), including the −0.10 THz floor, 0.02 THz convergence tests and exclusion of only three identified translations at Γ. An ambiguous direct translation assignment is inconclusive.
- Require qualification **and** four nonnegative minima for a strict daughter. Array order is (3³,16³), (3³,32³), (4³,16³), (4³,32³). The [extra checks](../pusher/qscan.py) are a separate sensitivity analysis. Fixed screening and harmonic force cells at the relaxed lattice are distinct from variable-cell daughter optimization.

## What was verified

```bash
python -m unittest tests.test_lowk -v
pusher sample tests/fixtures/lowk/mp-1226757 --device cuda:0 \
    --parent-id mp-1226757 --seed 29 --out results/lowk-regression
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
