# Embedded 16³ phonon mesh

Worker 15 measured mesh reuse separately from adaptive verification. The benchmark script keeps both force cells enabled in each arm. See the [v1.4 comparison](release-1.4.md) for the combined pipeline.

The [production solver](../pusher/mesh.py) now evaluates 32,768 q points per original cell and force lattice instead of 36,864, an 11.1% reduction. An accepted reduction multiplies both counts by the determinant of its expansion matrix in the primitive basis. Every original wavevector and mode still contributes to the same [convergence tests](architecture.md#5-test-harmonic-stability).

The fine grid stays batched. The extra buffer holds 4,096 × 3 float64 values per site of the original relaxed cell, or 96 KiB per site. For 48 sites this adds 4.5 MiB. The solver keeps neither a full fine-grid spectrum nor a full list of wavevectors.

## Wall time

The [benchmark](../experiments/mesh_benchmark.py) compared the v1.3 code at `5695ca2` with the embedded implementation on one logical CPU of an AMD Ryzen Threadripper PRO 9955WX, using Python 3.12, NumPy 1.26.4 and Phonopy 4.11.0. Each case used the same signed forces and baselines in a fresh temporary directory. After warming both paths, four timed pairs alternated which version ran first. The table reports median wall seconds per case across both force cells. Totals sum the per-case medians.

| Case | Sites used / original | Mesh v1.3 | Mesh embedded | Mesh saving | Qualification v1.3 | Qualification embedded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ZrIr parent | 2 / 2 | 0.147 | 0.127 | 13.4% | 0.178 | 0.158 |
| mp-1187004, reduced | 4 / 8 | 0.890 | 0.781 | 12.3% | 1.297 | 1.187 |
| mp-1183277, reduced | 5 / 10 | 1.237 | 1.089 | 12.0% | 1.371 | 1.220 |
| mp-1256, representative 2 | 9 / 9 | 2.073 | 1.860 | 10.3% | 2.233 | 2.019 |
| mp-1256, representative 3 | 12 / 12 | 3.931 | 3.483 | 11.4% | 4.198 | 3.749 |
| **Total** | | **8.278** | **7.339** | **11.3%** | **9.276** | **8.333** |

The mesh clock covers the dense transforms, eigensolves, frequency digests and statistics. Qualification also covers input loading, force-constant reconstruction, Γ checks, parent conditioning when needed, measurement writes and the decision. It saved **10.2%** across these five cases. The clocks exclude input staging, relaxation, force generation and independent replay. The savings apply to the measured CPU stages only. See the [individual timings and numerical results](evidence/mesh-benchmark.json).

## Numerical equivalence

A separate validation pass checked nine archived structures, including the five timed cases, across both force cells. All decisions, reasons and strict versus tolerance-only outcomes agreed. This included a parent saddle, stable targets, a real-space instability, a force-cell conflict and inconclusive results from each convergence test.

| Check | Result |
| --- | --- |
| 32³ signed frequencies | All 18 digests identical |
| 16³ signed frequencies before Γ masking | 1,597,440 compared, maximum absolute difference 4.18 × 10⁻¹² THz |
| 16³ minima after masking | Maximum absolute difference 2.17 × 10⁻¹⁴ THz |
| Unstable modes and q points | Identical counts on all 36 grids |
| Independent Phonopy replay | Maximum discrepancy 1.82 × 10⁻¹³ THz against the 2 × 10⁻⁵ THz limit |

Both implementations passed direct replay at their reported minima. Replay also checked every q point for the five qualifying structures. Floating-point differences between the two transform sizes can change the coarse frequency digest and which point attains a tied minimum. Seven of the 18 coarse grids switched from q to −q modulo a reciprocal lattice vector. Direct Phonopy evaluation at both coordinates gave a maximum difference of 4.44 × 10⁻¹⁵ THz.

The [mesh tests](../tests/test_mesh.py) also compare the extracted bands to direct Fourier evaluation, check digests in native grid order and count eigensolves. They cover ordinary cells, diagonal reductions, non-diagonal expansions with determinants two and six, batches with odd row counts and a zero-frequency optical branch at Γ.

## Reproduction

Use the pinned environment and a checkout containing the v1.3 commit. The following runs the three bundled cases. Use a fresh scratch directory for extracting the original source and the demonstration.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
scratch=$(mktemp -d)
git archive 5695ca2 pusher/mesh.py pusher/physics.py pusher/force_constants.py | tar -x -C "$scratch"
tar -xzf demo/ZrIr-evidence.tar.gz -C "$scratch"
python -m experiments.mesh_benchmark --baseline "$scratch" --repeats 4 \
    "$scratch/ZrIr/parent" tests/fixtures/physical/2 tests/fixtures/physical/3
python -m unittest tests.test_mesh tests.test_reduction tests.test_pipeline -v
```

Supply additional parent or evaluation directories as positional arguments. The extracted `$scratch/ZrIr/parent` replaces the local demo path in the archived results. The two reduced cases and additional validation cases use local archives identified by the source paths in the results. Set `--repeats 0` to run only the numerical checks. The benchmark imports the old mesh, physics and force-constant modules from the supplied trusted source and shares all other code with the current checkout. It copies only force inputs for each timed run, so a saved measurement cannot bypass either solver.
