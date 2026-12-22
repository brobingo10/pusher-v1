# Pusher v1.1 variable-cell model card

In the v1.2 CLI, select the v1.1 research weights and zero-pressure daughter relaxation with `--generator flow --cell variable`. The frozen v1.1 branch uses `--cell variable` alone. They are research checkpoints for ordered crystals with a stationary unstable parent under the pinned TACE potential. The benchmark calls this model **VC**.

| Component | File | SHA-256 |
| --- | --- | --- |
| Joint Coefficient Flow | [pusher-tace-joint-vc.pt](../pusher_model/weights/pusher-tace-joint-vc.pt) | `3ac7515126e2b643eaff826b85c9d81fd6e8a5ea6972784d2298f6cde20eaa83` |
| Learned Portfolio | [pusher-selector-vc.json](../pusher_model/weights/pusher-selector-vc.json) | `5304d2b4499ab3bb4e5bac4c66f14351a3c5f7b6f468d944e459d5d97db793bb` |

The unmodified TACE-OAM-L encoder and potential are external. Their checkpoint SHA-256 is `448ff14c92d0fe29b8f038e98ffad02bccfc77012d85cc29cc2e7a7a8b1e4a5a`. See [source credits](../THIRD_PARTY_NOTICES.md).

## What the model learns

Portfolio builds a distribution over commensurate generation cells and compatible soft-mode sets. The joint flow transports random signed coefficients in the selected real mode subspace, conditional on the stationary parent. It uses eight integration steps. Soft motion is capped at 0.25 Å RMS and 0.5 Å on an individual site. The residual transverse displacement is damped and the mass translation is removed.

Training used variable-cell endpoints. The modeled displacement is the site-registered internal motion pulled back to the reference lattice, with translation and periodic images resolved. This lets the v1 architecture use the data without treating homogeneous strain as an atomic mode. The sampler produces atomic kicks at the chosen parent lattice. Zero-pressure relaxation then optimizes internal positions **and** the lattice. The model has no direct strain output. Candidate structures require physical checks after relaxation.

## Frozen data and splits

The local `07_variable_cell_dataset/release` resolved to `d555a692e64e14af`. The manifest SHA-256 is `2d164618017e296506676ba8e36548230b5ff3d746f425793b503f906017b60b`. The [split audit](variable-cell/split-audit.json) checked all 60 indexed hashes and reconciled the 16,384 registry records with snapshot `6345bb63e6f7f31c`. The eight reserved roots remain separate from fitting and from the principal test. No root or reduced formula crossed partitions. The audit also checked identifiers, geometry and spectrum hashes, lineage classes and endpoint classes.

| Partition | Registry roots | Stationary saddles | Roots with default labels | Conditioning parents | Default pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 13,229 | 2,040 | 478 | 669 | 855 |
| Validation | 1,588 | 237 | 25 | 26 | 36 |
| Test | 1,559 | 222 | 21 | 21 | 30 |
| Reserved | 8 | 8 | 6 | 12 | 12 |

Published pair totals describe successful labels. They cannot define the denominator of a prospective search. Test eligibility uses only the stationary parents and their mode catalogs. Training and split audits read index metadata and hashes. No validation or test outcome enters fitting, feature normalization, cross-fitting or candidate generation. The refit cannot address any overlap in the original external foundation model's pretraining corpus.

## Joint Coefficient Flow

All 855 train default pairs pass the release's strict and quality filters. They connect 669 conditioning parents to 647 distinct measured daughter hashes. There are 210 restart pairs and 645 staged transfer pairs. In total, 688 represent single hops and 167 represent released ancestor-to-endpoint shortcuts. Each pair has its registered basis and 598 have a second augmented basis. Each parent receives equal total mass divided among its pairs and their views. All 1,453 training targets agree with the independently projected 07 sidecar at stored precision. The audit checks the parent, branch, route, root, expansion flag and target coefficients.

The v1 joint trainer initializes a new velocity field with 57,628 trainable parameters, keeping TACE frozen. It uses the asinh coefficient transform at 0.1 Å, seed 13, 50 epochs, minibatches of 128, AdamW at 0.001, weight decay 0.01, gradient norm clipping at 1 and a cosine learning rate schedule. The saved model is the final epoch. The weighted training loss went from 4.316 to 2.871. See the [plan](variable-cell/flow-plan.json) and [epoch history](variable-cell/flow-history.json).

## Learned Portfolio

Four heads were trained from scratch with the v1 feature definitions, prediction interface and sampling constants. The dataset contains sparse, historically chosen actions. Missing choices have no label. A strict outcome means a verified qualified representative with all four minima nonnegative. Tolerance-only, inconclusive, failed and unstable measured outcomes receive zero strict credit. Unlaunched alternatives are excluded altogether.

[Observation construction](../pusher_selector/vc_labels.py) verifies the actual launch direction, initial geometry, wavevector, branch indices, real rank, signed frequency, generation matrix and endpoint proof. It removes 839 multi-hop route records from action supervision, 242 repeated descriptions and 226 unlaunched transfer aliases. The actual recorded kick defines the action. The larger basis used as a displacement training view would give incorrect action labels.

| History | Measured train jobs | Mapped one-hop actions | Strict | Conditioning parents | Roots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simultaneous restart of the kick | 1,152 | 1,104 | 216 | 984 | 930 |
| Transfer from the earlier fixed-cell endpoint | 862 | 827 | 521 | 574 | 513 |

The historical transfer starts with an already selected, pre-relaxed endpoint. Its higher hit fraction reflects a different search path and selection process. The counts above overlap in parent and family membership. Across actions and displacement supervision there are 1,656 conditioning parents, 1,448 roots and 1,447 formulas.

| Head | Supervision used | Fit |
| --- | --- | --- |
| Cell | 1,069 restart cell observations after averaging repeated orientations within a mode set and then distinct observed sets | Binary logistic, penalty 0.03. The winning training-fold setting uses restarts only and no paired loss. |
| Mode set | 19 restart comparison groups and 35 transfer groups, each within one parent, regime and cell | Binary plus within-group comparison, penalty 0.30, comparison weight 0.25, transfer weight 0.50. |
| Duplicate | 19 pairs of successful restart actions and 166 transfer pairs, averaging repeated unordered cell pairs to 19 and 155 observations | Binary same-representative prediction, penalty 0.30, transfer weight 0.25. |
| Relative power | 564 default displacements with a registered basis, a choice of folded blocks and resolved signal | Conditional distribution over folded eigenspaces, penalty 0.03. Both regimes contribute. |

Within a regime the fit balances parents. For binary heads using both regimes a training-only transfer indicator absorbs part of the base-rate difference. The exported intercept is evaluated for simultaneous restarts. The power head uses normalized projection power. Its parent-level normalization respects the signal-strength weights. Shortcut labels are eligible for this displacement target.

Five folds use a deterministic hash of the reduced formula, always within training. Cell hyperparameters were selected from 27 combinations by mean held-out formula log loss on restarts. The other three specifications were fixed, with stronger regularization for the sparse binary comparisons. Only two of the 19 restart mode groups and eleven restart cell groups have differing outcomes. The duplicate head sees only 15 restart conditioning parents. These heads should be treated as ranking signals with limited evidence for calibrated success probabilities. No synthetic failures or unobserved action rewards were fitted.

See the [action audit](variable-cell/labels.json) and [selection grid](variable-cell/selector-cv.csv).

## Validation diagnostics

The [coefficient scores](variable-cell/validation.json) use 512 draws with matched random streams per scheduled validation projection, averaged first within each of 25 roots. Five of the 36 scheduled projections have negligible target overlap. Lower energy score is better. These are distributional scores on transformed coefficients before the deployment caps. They are unrelated to crystal energy in eV.

| Score | v1.0 | VC | VC minus v1.0, 95% paired root interval |
| --- | ---: | ---: | ---: |
| Signed coefficients | 1.0055 | 0.9885 | −0.0171 [−0.0432, 0.0085] |
| Mode amplitudes | 0.8348 | 0.7881 | −0.0467 [−0.1051, 0.0116] |

Both intervals include zero. The [selector diagnostics](variable-cell/selector-summary.csv) report log loss and cross-entropy. On observed training restart cells the cross-fitted log loss was 0.4594 against 0.4894 for a fold-mean predictor. This is a development estimate because the same folds selected the cell recipe. All 53 historical validation launches were staged. The cell head's mean log loss on 47 grouped observations across 33 formulas was 1.2376 versus 1.5593 for v1.0. The validation duplicate labels had no positive examples, and the mode comparisons span just four formulas. These sparse, selected measurements cannot establish the efficiency of fresh simultaneous perturbations. That question is addressed by the independent paired physical benchmark.

## Intended use and limits

Use the two checkpoints together with the locked four-attempt Portfolio strategy (`--max-sites 48`) for the principal model. A first deterministic mode selection anchors the portfolio. The separate learned-only strategy removes that anchor and changes the policy. Both produce stochastic proposals. A different device, seed or draw count can change the structures. The finite harmonic tests apply to the TACE-OAM-L potential at the relaxed cell. They do not establish stability for every wavevector, stability under all homogeneous strains, DFT accuracy, synthesizability, thermodynamic ranking or finite-temperature stability.

## Inference and verification

Use the [installation guide](../README.md#quick-start). For an already screened parent and a direct sampling seed, try

```bash
pusher sample examples/mp-1256 --max-sites 48 --generator flow --cell variable --device cpu --samples 4 --seed 29 --out results/variable
pusher evaluate results/variable --device cuda:0
pusher verify results/variable
```

For raw inputs, `pusher generate crystal.cif --generator flow --cell variable --device cuda:0 --out results/new` first screens the parent at fixed lattice. The generation cell and site order stay unchanged through proposal sampling. Evaluation reads the daughter policy from the run's plan. The [variable-cell stage](../pusher/variable.py) uses ASE BFGS with a FrechetCellFilter scaled by N sites, zero external pressure, no strain masks and up to 300 updates. Both the last optimizer observation and the independently wrapped and rebuilt endpoint must pass maximum site force ≤ 0.0005 eV/Å and maximum absolute principal stress ≤ 0.01 GPa.

An eligible daughter has lower energy than the undisplaced parent in its generation cell and differs from it under the parent-equivalence test. Grouping proceeds in ascending final maximum force with the unscaled bidirectional v1 StructureMatcher. The harmonic checks retain two force cells (3³ and 4³), two meshes per cell (16³ and 32³), a −0.10 THz qualification floor and the v1 0.02 THz agreement check. Only a qualified group with all four minima ≥ 0 THz earns strict credit. See the [physics documentation](architecture.md) for the v1 qualification and grouping rules. The new CPU verifier replays positions and lattices using archived energies, forces and stresses, and checks the signed force evidence for phonons.

Run `pusher verify results/variable --extra-q` or `verify("results/variable", extra_q=True)` to check for negative modes between the primary mesh points. For each strict group, the [CPU scan](../pusher/qscan.py) covers the remainder of the 64³ mesh, 512 Sobol points, 39 near-Γ points, neighborhoods of the primary minima and periods 3, 5, 6 and 7. It uses both force cells and checks inversion symmetry. Look for `nonnegative` in `extra-q.json`. A negative result is reason to investigate even when the frequency lies above the −0.10 THz tolerance. The scan leaves the primary report and exports unchanged.

The report includes nominal calls and atom evaluations for the completed calculation. For N sites and S optimizer updates, a draw costs N(S + 3) evaluated atoms, including the parent reference, start and wrapped rebuild. A representative with both force cells adds 2N + 546N² evaluated atoms. These counts exclude training, parent screening, proposal generation, retries and CPU verification. Count each strict representative once, even when several draws converge to it.

To measure v1.0 under the same variable-cell relaxation, pass both original weights as explicit overrides. For the historical fixed-cell run use `--generator flow --cell fixed`.

```bash
pusher generate examples/mp-1256 --max-sites 48 --generator flow --cell variable --out results/v10-vc --seed 29 \
    --checkpoint pusher_model/weights/pusher-tace-joint.pt \
    --selector pusher_model/weights/pusher-selector.json
```

## Reproduce the training runs

Supply the local complete variable-cell dataset project and its supporting records. The `release` symlink must resolve to the frozen snapshot shown below. Both trainers read the snapshot in place. Place all outputs in a new directory. The selector checks one-hop launch metadata, direction records, endpoint proofs and mode catalogs, which are external to the small training subset shipped with v1.0.

```bash
snapshot=$(realpath /path/to/07_variable_cell_dataset/releases/d555a692e64e14af)
printf '2d164618017e296506676ba8e36548230b5ff3d746f425793b503f906017b60b  %s/manifest.json\n' "$snapshot" | sha256sum --check
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p results/retrained
pusher train --snapshot "$snapshot" --out results/retrained/flow --device cuda:0 \
    --cache results/retrained/train.pt --epochs 50 --batch-size 128 --lr 0.001 --seed 13
pusher train-selector-vc --snapshot "$snapshot" --out results/retrained/selector --workers 4
sha256sum results/retrained/flow/final.pt results/retrained/selector/selector.json
```

The [selector trainer](../pusher_selector/vc_train.py) writes the label inventory with exclusions, observed families, formula folds and selection grid in the output directory. Use the dedicated `train-selector-vc` command for this release. The older `train-selector` and `validate` commands use the historical fixed-cell data format. Exact floating-point results depend on hardware, graph batching and the pinned environment. Rebuilds on a different machine can differ on marginal cases.
