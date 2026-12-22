# The v1.0 fixed-cell calculation

Use `--generator flow --cell fixed --max-sites 48` for this pathway. See [LowK](lowk.md) for the current default.

[The pipeline](../pusher/pipeline.py) separates generating starts from measuring them. A [session](../pusher/runtime.py) holds the frozen models and calculator for one serial worker. Its two TACE instances share the same upstream checkpoint. The native encoder supplies descriptors to the flow. The fused OpenEquivariance calculator supplies energies, forces and stress to the physical tests. The runtime isolates their acceleration settings and disables TF32. Use separate processes for concurrent devices.

## 1. Identify a stationary saddle

[Input handling](../pusher/structures.py) converts ASE lattice rows to the archive's lattice **columns** in Å. Fractional positions and site order travel with the species. No primitive standardization or cell optimization precedes the calculation.

[Relaxation](../pusher/physics.py) uses ASE BFGS with at most 300 steps. After wrapping and rebuilding the atoms, the maximum site force must be ≤ 0.0005 eV/Å. The two force cells below must each have a baseline maximum force ≤ 0.001 eV/Å and a 32³ minimum below −0.10 THz. A conflict, inconclusive Γ translation test or unconverged parent stops generation. The 3³ force constants and original 8³ spectrum provide the conditioning data.

A screened directory supplies `protocol.json`, `screen.json`, `parent.json` and `spectrum.npz`. Pusher checks the protocol, recorded decision, grids, hashes and spectrum binding before sampling. This path trusts the prior parent measurements. Only raw-input runs contain the evidence to replay those measurements locally.

## 2. Select supercells and modes

[Portfolio](../pusher_selector/schedule.py) builds one schedule per parent. For column lattice A and integer matrix H the generation cell is AH. Every selected wavevector q must satisfy qᵀH ∈ ℤ³. The [cell search](../pusher_selector/space.py) intersects integer kernels, merges equivalent translation lattices in Hermite normal form and enforces the site budget. Conjugate pairs and degenerate branches stay together.

The primary catalog preserves the 8³ mode IDs. [Fourier interpolation](../pusher_selector/catalog.py) adds affordable periods three and six from the parent force constants. Periods five and ten are a fallback when needed. For multiple draws, a feasible default of up to three deep, compatible unstable eigenspaces anchors the portfolio. The remaining draws use conditional cell and set probabilities with a soft redundancy penalty based on prior choices. A single draw uses the learned distribution directly. Selection sees no daughter outcomes or previous relaxation results.

## 3. Generate a displacement

[The frozen encoder](../pusher_model/tace_encoder.py) exposes 64 invariant scalars per site after the fifth TACE layer on the native 6 Å graph. [JointVelocity](../pusher_model/joint_flow.py) has width 96 and 57,628 trainable parameters. It combines average and mode-weighted site descriptors, static mode features, pooled amplitudes and bounded directional bond responses within 4 Å.

For N sites, scale each rank-k Cartesian basis block to Frobenius norm √(Nk). Concatenate the blocks into B and repeat the square root of each site mass three times on the diagonal of D. A translation-free Cartesian field u projects to signed coefficients in Å via

```text
c = pinv(D B) D u
```

The source mixes 0.05 Å soft-mode and 0.01 Å isotropic noise. Project the source and divide by 0.05 Å. For target radius r = ‖c‖, train along a linear path to c · asinh(r / 0.10 Å) / r with zero mapped to zero. Joint processing permits relative sign and phase changes within the selected space. Eight Euler steps transport the source. After decoding, scale the soft component uniformly to at most 0.25 Å RMS and 0.50 Å peak. Add transverse source noise attenuated by (1 − 2/8)⁸ and remove the center-of-mass translation. The limits apply to the soft component. The default flow needs no finite-amplitude force probes.

## 4. Relax and group candidates

[Evaluation](../pusher/evaluation.py) uses unrounded JSON geometries. It relaxes each start with the same fixed-cell criteria and compares the energy with that of the undisplaced parent in the **same expanded cell**. Discard nonconverged endpoints, parent returns and endpoints without a strictly lower total energy.

Both comparisons use element-aware pymatgen StructureMatcher, accept a match in either direction and disable rescaling.

| Comparison | ltol | stol | Angle | Primitive reduction and supercell matching |
| --- | ---: | ---: | ---: | --- |
| Parent return | 0.00001 | 0.002 | 0.001° | Off |
| [Distinct minima](../pusher_model/release_geometry.py) | 0.02 | 0.05 | 1° | On |

Process candidates in ascending residual force and greedily group each with the first matching representative. Measure phonons once per group. The representative's decision propagates to its members. Count distinct daughters separately from successful draws.

## 5. Test harmonic stability

[Force constants](../pusher/force_constants.py) use signed ±0.01 Å displacements, Phonopy symmetrization level 2, symmetry precision 10⁻⁷, frequency factor 15.633302 and no non-analytical correction. Qualification requires Γ-centered 16³ and 32³ meshes for both 3³ and 4³ force supercells. Exclude only the three verified rigid translations at Γ. Ambiguous translation assignments are inconclusive.

Each force cell needs one 32³ solve. The [mesh implementation](../pusher/mesh.py) extracts the 16³ frequencies using the same original-cell address test as direct replay. For expansion matrix H, primitive address a and offset s, the row vector (a + s) H must have three even components. Adding two to any component of a preserves this test, so a 2³ tile determines all extraction strides, including for non-diagonal H. The selected points on that tile give the coarse offsets (a + s)/2 in primitive coordinates.

The solver streams fine-grid batches and stores the coarse frequencies in their own offset and address order. Each mesh hashes all signed frequencies before masking the three Γ translations. A standalone 16³ transform can differ in roundoff, so its digest and the representative of a tied minimum can change. See the [equivalence checks and timings](mesh-benchmark.md).

[Decision rules](../pusher/mesh.py) apply the following tests to each representative.

1. Both undisplaced supercells have maximum force ≤ 0.001 eV/Å.
2. Both 32³ minima are ≥ −0.10 THz. Each 16³ minimum must lie on the same side of this floor as its 32³ counterpart.
3. Within each force cell, if either minimum is negative, the two minima differ by at most 0.02 THz. The two 32³ minima across cells must always agree to within 0.02 THz.
4. **Strict** additionally requires all four minima ≥ 0 THz. The report lists them in order (3³,16³), (3³,32³), (4³,16³), (4³,32³). The qualified count includes the strict subset.

In new daughter evaluations, a failed 3³ translation test or a failure of any of the above qualification conditions within 3³ ends verification before 4³ force collection. A possible tolerance-only pass always continues. [Adaptive verification](adaptive-verification.md) changes the available evidence on rejections. The parent screen and physical thresholds stay the same.

[Replay](../pusher/replay.py) reconstructs BFGS steps from stored forces with a 10⁻⁸ Å update tolerance. It checks direct Phonopy frequencies at every mesh point for qualifying daughters and checks extrema for rejected cases, with minimum discrepancies below 2 × 10⁻⁵ THz. Replay checks recorded numerical evidence, group decisions and exported JSON. CIF files are for visualization. It does not recompute TACE forces.

The frozen [physics policy](../pusher/physics.py) has SHA-256 `07cbe9be7ea87e65c4e6a17f2dc03838f4c5317dab03479cc339203c014edda6`. Preserve the entire run directory for replay. Use a separate protocol identifier for changed physical criteria.
