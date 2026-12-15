# Method and evaluation

## What the model can see

The input is an already screened saddle. Portfolio chooses the original generation cell and compatible unstable eigenspaces. As in v1.0, it can interpolate the **existing parent** force constants to construct its catalog. The conditioner sees this parent, the selected cell and eigenspaces, frozen TACE descriptors and a fixed bank of unrelaxed force probes. No phonons are computed on an intermediate structure. No daughter, trajectory, successful scan direction or later outcome enters generation.

All selection, fitting and development use the training partition of release `6345bb63e6f7f31c`. Only validation supplies the reported held-out results. [data.py](anharmonic/data.py) restricts partition requests before opening a release. The v1 loader verifies the mixed files by byte digest and decodes only the requested partition. The train and validation parent and formula keys are disjoint. No test records were selected, decoded, used for model decisions or evaluated.

## A small bank of signed forces

[probes.py](anharmonic/probes.py) reuses v1's native frozen TACE force routine and the earlier radial probe conventions. The v1 basis B has one block per real eigenspace. Its block of rank k has squared Frobenius norm Nk for N sites. The displacement dual is pinv(DB)D with D the diagonal of square roots of masses. The dual maps displacements into signed coefficients. A generalized force per site uses the work-conjugate map Bᵀ/N.

For each selected block we project the same deterministic ambient Gaussian field in the cell frame onto the mass-weighted subspace. We convert back to Cartesian displacements, remove mass translation and normalize to unit Cartesian RMS. The seed 78197 is independent of the model and Portfolio randomness. An orthogonal change of basis within a block leaves the physical ray unchanged. The fixed field depends on the parent site order. It does not average all possible orientations of a degenerate block.

For unit field v = Bp, define a = min(0.075 Å, 0.15 Å / maxᵢ‖vᵢ‖). The only new force measurements are F₊ and F₋ at ±av. Take F₀ from the mapped parent. Form h = −Φv from all mapped harmonic blocks, using their existing multiplicity weighting once. Along a soft direction s = vᵀh/N is positive. Put Dₐ = a max(s, 0.001 eV/Å²) and q = 0.075 Å / a.

```text
E = ((F₊ + F₋)/2 − F₀) q  / Dₐ
O = ((F₊ − F₋)/2 − ah) q² / Dₐ
e = BᵀE / N
o = BᵀO / N
```

These residuals isolate leading even and odd terms of the force beyond the harmonic approximation. They contain higher-order terms and potential numerical error. They are not full third- and fourth-order force-constant tensors. For a locally cubic and quartic energy, the factors q and q² compensate the peak-induced change of radius. Small stiffness and tiny radii can amplify errors. Nonfinite or inconsistent inputs fail explicitly.

The six channels are asinh of |pᵀe|, pᵀo, ‖e‖, ‖o‖, RMS(E), RMS(O). Reversing the ray negates p and o and preserves e. The two parallel channels agree with the signed radial implementation up to the absolute value on the even term. [The train-only audit](reports/probe-audit.json) checks the mapping, signs and force projections against 32 stored rank-one rays.

## Conditioning the velocity

[velocity.py](anharmonic/velocity.py) keeps the v1 source, asinh target chart, bond covariants and time embedding. A bias-free 6 → 48 → 24 projection adds standardized and clipped invariants to the static mode embedding. The primary scaling moves the reference radius to 0.25 Å. Before asinh, multiply even channels by ρ = 0.25/0.075 and odd channels by ρ². This changes the feature scale without measuring at 0.25 Å.

For transformed state z let u = z / √(‖z‖² + 0.0025). For each ray use α = pᵀu / ‖p‖. Bound the response vector y by y / √(1 + ‖y‖²). Sum bounded ρe times α² and bounded ρ²o times α³ to make two additional covariant axes. Their overlaps feed the mode embedding, and their learned mode-wise gates contribute directly to the velocity. Each contribution is unchanged by reversing the measured ray and transforms under joint coordinate rotations. Cross-mode components of the measured forces survive. One ray per block cannot determine all mixed derivatives.

| Training name | Input and readout |
| --- | --- |
| `masked` | Upstream velocity only, dormant PES layers |
| `scalar` | Two parallel channels |
| `invariant` | All six channels |
| `vector` | Six channels and the two covariant axes |
| `mixed` | One normalized sum of block rays, with block-projected invariants and axes |
| `scaled`, `scaled_vector`, `scaled_mix` | Rescaled versions of invariant, vector and mixed |

The velocity has 59,308 parameters for the primary model and 57,628 active parameters for the baseline. The measured tensor bank is computed only once per distinct selection within a portfolio. All eight Euler updates reuse it. The final soft field keeps the 0.25 Å RMS and 0.50 Å peak caps. The same attenuated transverse source is restored and mass translation removed. See [the solver interface](INTEGRATION.md).

## Training and controls

[cache.py](anharmonic/cache.py) recreates the 543 training pair projections and 399 expanded views, hence 942 rows from 351 parents. It reloads full mapped harmonic blocks where v1 needed only geometry. Repeated views of the same parent, spectrum and selected tuple share probes. The unconditioned tensors and labels matched the pinned v1 training cache exactly. Fresh queries on 886 unique views used 1,936 rays, 3,872 force evaluations and 99,726 evaluated atoms. Mixed comparisons reused single-block measurements and added 1,076 evaluations and 30,388 atoms.

[train.py](anharmonic/train.py) uses the same per-view weights, width 96, 50 epochs, batch size 128, AdamW, learning rate 0.001, cosine decay to 0.00005, weight decay 0.01 and gradient clipping at 1.0. It initializes shared weights first and uses v1 streams for each epoch's permutation, source and path times. The seed-13 masked refit matched all 16 shipped velocity tensors bit for bit. The production checkpoint itself supplies the primary control.

We grouped internal folds by SHA-256 of formula modulo five and repeated fits with seeds 13, 17 and 29. Every held-out view used 64 common draws. We selected `scaled_vector` by the training-fold amplitude criterion before the validation comparisons. Its nearly tied `scaled` control tests whether extra covariant axes help. [The plan](PROTOCOL.md) separates primary and exploratory results. A `zeroed` diagnostic disables both probe inputs on the fitted primary network. An `axes_off` diagnostic keeps its six invariants and removes its additional vector information. Neither refits the model.

Two further controls examine information and cost.

- [The scan predictor](anharmonic/distill.py) learns two parallel response channels from 4,949 single-eigenspace training paths, including unsuccessful ones. The predictor sees the original v1 mode features only. The scalar flow weights remain fixed. Formula folds are aligned between models. The rays on newly selected subspaces may differ from archived scan rays.
- [The quartic readout](anharmonic/radial.py) takes the decoded v1 soft direction and one signed pair **per draw**. With the parent residual subtracted, the projected force is approximated by sr + br² + cr³. We determine b and c directly from the pair, choose the first positive inward turning point of the force within the v1 limits, and otherwise use the cap. It changes only soft radius, retains the v1 sign and transverse component, and requires no iterative search. The learned model never uses this heuristic.

## What each diagnostic measures

**Training scans.** [scans.py](anharmonic/scans.py) uses the second signed magnitude a on each training path. It predicts the sign and asinh-transformed energy in meV/atom at 2a and 10a/3. The harmonic reference uses curvature, amplitude, field moments, masses, site and mode counts and the signed parent force. The augmented regression adds the measured parallel residuals. Both use quadratic ridge regression fitted inside formula folds. Each parent has equal total weight. An analytical comparison integrates the force polynomial, including the initial parent force. Archived radii may be capped or extended. The scans diagnose a local physical signal, independent of any relaxed outcome.

**Coefficient views.** [score.py](anharmonic/score.py) uses 512 common draws and the v1 evaluation seed 177. The scheduled diagnostic uses a deterministic parent-only subset, with the target periodically averaged into that cell and mass projected. It differs from the full stochastic Portfolio pipeline. The archive diagnostic uses recorded mode sets and their expansions with at least two blocks. These selections reflect the target acquisition process. They are useful for studying the conditional distribution in an informative subspace, and optimistic for deployment.

For distance d, samples X and target y, the distributional energy score is

```text
meanᵢ d(Xᵢ, y) − sumᵢ≠ⱼ d(Xᵢ, Xⱼ) / (2D(D−1)).
```

Lower is better. This statistic is distinct from the physical potential energy. Signed and amplitude scores use the radial asinh chart on coefficients and its vector of per-eigenspace norms. RMS uses the corresponding Cartesian field in Å. We report raw and v1-capped predictions against the original target and a sensitivity analysis capping both sides. Direction compares signed unit coefficient vectors. The axis score uses the sign-independent distance √(1 − cos²θ) in rank greater than one. Composition compares the fractions of squared coefficient norm allocated to each mode block. Targets with norm ≤ 10⁻⁶ Å remain in amplitude and signed scores and are excluded from angular diagnostics.

**Actual four-draw portfolios.** [portfolio.py](anharmonic/portfolio.py) represents each full field by a finite Fourier transform over parent-image cosets. It compares heterogeneous cells in a common Cartesian RMS space, checking Parseval and every start–target cross term against v1 periodic averaging. A translation-averaged projector provides an orientation diagnostic insensitive to global sign and parent-cell translations. The finite ensemble uses the exact D² dispersion denominator because portfolio draws are dependent. Each proposal is compared against all archived displacements for its parent. The full archive also contains relaxation outside the selected space, so the absolute score has a different scale than a projected score.

**Starting energies.** [decompose.py](anharmonic/decompose.py) evaluates the original starts and two counterfactuals exchanging only Cartesian soft RMS or direction, restoring the same transverse field and reapplying caps. The baseline energy is evaluated in the same expanded cell. The two originals and two swaps plus the parent use five extra diagnostic energy requests per draw pair. They never guide sampling, resampling, relaxation or qualification. Energy and geometry changes need not imply a different final minimum.

## Endpoint criterion

[physical.py](anharmonic/physical.py) processes sealed proposals only. The GPU worker calls the v1 fixed-lattice BFGS, comparator and signed-force routines. The stock evaluator then consumes the stored evidence in a CPU worker with no calculator available. It repeats the grouping, qualifies the same representatives, reconstructs trajectories, replays the phonon results and exports structures. Any mismatch or need for a missing force raises an error.

The parent reference and relaxed cell have identical lattice and composition. The limit is 300 BFGS steps and 0.0005 eV/Å maximum rebuilt force. Parent returns, unconverged results and non-lowering endpoints fail. Remaining results are grouped in ascending residual-force order with the v1 element-aware StructureMatcher. One representative per group is measured. A decision propagates to its draws. The primary outcome counts **distinct strict groups per parent within each four-draw budget**.

The separate single-proposal comparison invokes Portfolio with `samples=1` on the same 34 labeled parents and three seeds in both arms. With one proposal Portfolio uses the learned distribution directly. With four, Portfolio can anchor the first draw. The two schedules have different selections and separate baselines. Each one-draw success contributes exactly one strict group within that budget. Cross-seed deduplication uses the same matcher as the primary analysis.

The [v1 stability rules](../../docs/architecture.md) require valid translations, force baselines, mesh and force-cell agreement, and the −0.10 THz tolerance. Strict additionally requires nonnegative retained minima on 16³ and 32³ meshes for both 3³ and 4³ force cells. Qualifying representatives undergo independent full-grid Phonopy replay from the recorded forces. The supplementary [off-grid check](anharmonic/sensitivity.py) solves additional fractional points only on final strict representatives, preserving the original labels. A finite harmonic test with one potential and fixed lattice cannot establish continuous-zone, first-principles, variable-cell or finite-temperature stability.

## Accounting and uncertainty

[cost.py](anharmonic/cost.py) checks measured calls against nominal work. Each displaced geometry counts once even when evaluated in a batch. One n-site draw taking t BFGS steps nominally costs t + 3 calls for reference, initial state, updates and rebuilt endpoint. Each force-cell scale K costs 1 + 6n more calls per measured representative. The baseline uses n evaluated atoms and the signed forces use 6n²K³. Actual calculator calls, including failed calls, are logged before aggregation.

The reported cost per distinct strict minimum sums work across **all** parents including failures, then divides by the total distinct strict count. Precheck cost includes proposals and relaxations. Full cost adds endpoint qualification. Counts exclude the common screened parent, one-time training, post-hoc energy swaps, timing experiments and additional CPU-only endpoint diagnostics. A force on a small generation cell and a force on a large supercell have different costs. Atom counts measure that difference approximately. Per-phase times sum proposal, GPU staging and CPU verification work. CPU verification overlaps subsequent staging. Shared-device timing, backend differences and structure-dependent neighbor counts limit timing comparisons.

On interruption, keep the sealed draws, original trace and completed records. The external trace records completed and failed calls that return control. The v1 force-cell meter charges before dispatch. For the two [interrupted jobs](PRIOR_MISSES.md#two-interrupted-baseline-jobs) we retained the digest and length of the trace prefix and the phase timestamps. Work includes every repeated call and one additional force-cell attempt independently charged before termination. Phase time through the last trace flush is estimated from those timestamps. No downtime is included. One single-proposal sampling process also stopped before sealing a draw. Only the completed sampling receipt contributes to measured cost. The unrecorded extra probe count lies between zero and twice the number of selected eigenspaces. We report that uncertainty separately.

[analysis.py](anharmonic/analysis.py) pairs studies by the original selections, probabilities, source draws and basis. Structural overlap uses maximum one-to-one matching. Across seeds we report both independent fixed-size budgets and one pooled discovery count per parent, greedily deduplicated in seed and representative order. Pooling charges all work and makes no claim about a single 12-draw Portfolio schedule. Archive matches use the same matcher. A minimum absent from the archive is only new relative to that reference.

Intervals use 20,000 paired percentile bootstrap resamples of whole formulas with seed 911. Keep targets, draws and repeated study seeds of the same formula together. For coefficient results average views within parent. For multi-fit summaries average the scores of the fits on each target, keeping a common parent bootstrap. Ratio intervals omit resamples with undefined denominators and expose the valid count. These are descriptive intervals. They do not adjust for multiple diagnostics, account for uncertainty from the fixed potential or remove acquisition bias.

## Motion along the final relaxation

[paths.py](anharmonic/paths.py) adds the change in ASE's unwrapped Cartesian positions to the emitted start and checks both ends modulo lattice vectors. It removes mass translation. Total motion is the sum over BFGS updates of each update's site RMS. Net motion is the RMS of the end-to-end displacement. Initial forces, motion and steps include unsuccessful attempts.

For directional error against an observed common daughter, restrict to paired strict draws with matching representatives and site-aligned final displacement fields within 0.02 Å RMS. Compare both starts to the mean of the two final fields. Report RMS amplitude error, angle in degrees and Cartesian vector error in the full field and in its selected-mode projection. The same-basin diagnostic conditions on both outcomes. It cannot detect gains from visiting a different basin. A shared crystallographic structure can also have distinct site assignments or symmetry-related orientations and fail this registration test.

## Replication and discovery

[Catalog export](anharmonic/catalog.py) retains each arm's first strict representative in seed and group order. A maximum one-to-one correspondence links the two arms. It checks the geometry and verification digests, strict counts, supplementary off-grid results and pooled overlap before packaging. Directory names use the zero-based representative draw number. The JSON carries the full-precision coordinates. CIFs serve as a visualization format.

The `occurrences` field lists every observed strict representative assigned to this geometry. The best and worst audit frequencies range across these observations. The `other_candidates` field includes all equivalent measured candidates in the other arm with their decisions, even when they failed. A `qualified` tag in that field denotes a tolerance-only result. A new strict group may therefore have a known geometric counterpart.

[Incremental discovery](anharmonic/discovery.py) measures complementarity with an independent v1.0 budget. For each ordered pair of different study seeds, begin with the original first-seed v1.0 strict set. Append either the second-seed v1.0 set or its paired alternative, retaining the same geometric matching and order. The increase in distinct count is the second portfolio's yield. Charge the entire second budget including failures and rediscoveries. Each parent contributes equally over the six orders in a three-seed analysis. Reuse one bootstrap weight for all orders of each formula. This is an exploratory calculation on previously completed portfolios and never controls sampling.

## Additional sensitivity checks

[Global scale and mode assignment](anharmonic/mechanism.py) use no new forces. On each training formula fold, regenerate 64 draws from the matching masked fit with CPU random streams. Average the amplitude score of the decoded v1 draws times exp(j/20), for integer j from −14 to 14. Weight parents equally within fit and give the three training seeds equal weight. These CPU draws differ from the original GPU development draws. Lock the minimizing scale before evaluating on validation. Apply it before both physical caps. Separately, use the scaled invariant model and the primary model with both additional axes set to zero. In each multi-mode view, cyclically shift the invariant rows by each nonzero offset. Preserve source draws, true harmonic features and padding. Average scores over shifts within view. Reproduce the original unshifted scores before comparing.

[Geometric bounds](anharmonic/shared.py) use the identical registered pairs from the path analysis. For target RMS t, the absolute amplitude error is at least max(0, t − 0.25 Å). On the unit-RMS v1 ray v let L be the smaller of 0.25 Å and 0.50 Å divided by the peak site norm of v. The best possible amplitude error at fixed ray is max(0, t − L). Separately, the minimum vector error uses the radius obtained by clipping the per-site inner product of v with the projected target to [0, L]. These bounds are retrospective and ignore any restriction on generating the indicated radii. All other fields are scored against the same reference for each draw. Only v1 and the primary model determine eligibility.

[Probe orientation](anharmonic/orientations.py) repeats the frozen seed-13 coefficient evaluation with three additional ambient Gaussian fields. Rank-one lines are unchanged under sign reversal. Only rank greater than one requires fresh queries. The full response vector, including its cross-block components, is replaced for each affected ray. Unaffected views must reproduce their previous scores. The cache key includes the original validation cache digest and the field seed.

[Endpoint mode character](anharmonic/character.py) examines each strict representative with a negative frequency in the supplementary audit. At its worst sampled wavevector, reconstruct both final force cells from the signed forces. Recheck the original mesh extrema and the worst off-grid frequency. In Phonopy's convention place √(mᵢ/Σm) along each Cartesian axis of site i to construct three orthonormal mass-weighted translations T. For the matrix V of lowest eigenvectors within 10⁻⁶ THz of the minimum, report ‖TᵀV‖² divided by the number of columns of V. This trace is invariant to rotations within the multiplet. No nonzero wavevector is removed from a minimum search. Comparing the two force cells at that same wavevector is a supplementary consistency diagnostic. The protocol retains all original flags.
