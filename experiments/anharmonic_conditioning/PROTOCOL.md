# Joint conditioning study plan

Started 2026-12-14 UTC. Use the frozen v1.0 checkout at `1644c005bb00a59c08bea3c72e21b19f5a42a2da`, snapshot `6345bb63e6f7f31c`, and original Portfolio policy. No selector fitting, changes to the shared data, or test-set evaluation.

## Development

- Check signed small-amplitude scans against larger displacements in the training partition. Keep all paths of the same formula together.
- Use only training data to design and choose the conditioning. For the joint task, use the same 543 pairs, 942 coefficient views, mass projection, weights, 50 epochs, optimizer and random streams as v1.0. Compare no-measurement and measured variants. Favor improved amplitude scores with no material deterioration in signed or angular scores on internal formula folds. No validation checkpoint selection.
- Use only the screened parent and selected subspace to make finite displacements. No target, archived direction, successful-branch indicator, previous relaxation, or daughter phonons can enter a generated start. Cache context before transport, preserving the eight-step solver and v1.0 clipping and transverse noise.

## Evaluation

- Primary physical cohort is **all 34 labeled validation parents**. Study seed 29, four attempts per parent, sites capped at 48, temperature and diversity 1. Report the 13 multi-label subset for historical comparison. Replicate with 47 and 83 if feasible. No selection of seeds based on results. Keep the joint training seed at 13 for physical runs.
- Match full initial source, basis, mapping, Portfolio probability, mode choices and seeds exactly per draw. Store complete proposals before any evaluation of those starts. Compare against fresh calculations with the production checkpoint. Score all attempts, including failures. No adaptive redraws. Use the unmodified v1 fixed-cell relaxation, matcher, force cells, meshes and independent replay. Endpoints only.
- Primary outcome is the change in **distinct strict minima per parent** at the fixed proposal budget. Also measure strict draws, tolerance-only groups, parent coverage, matched and new minima, pre-relaxation energies and relaxation burden. Count a qualified representative as strict only when all four retained frequencies are nonnegative. Preserve unresolved outcomes.
- Primary cost measures are actual force evaluations and evaluated atoms per distinct strict minimum. Charge probes by displaced geometry, relaxation with initial, reference and rebuilt endpoints, and final measurements with every signed displacement and baseline. Report timings separately. The parent is already screened in both arms. Pool numerators and denominators before taking ratios. Compare replicate budgets per seed and also deduplicate across seeds for pooled discovery.
- Separate coefficient diagnostics from physical success. Measure projected RMS in Å, per-mode amplitudes, signed vectors, unit directions and power shares. Do not assign a direction to zero targets. Include zero targets in amplitude and signed scores when projecting into a parent-only selection. Use identical Monte Carlo sources.
- Resample whole paired parents (or formulas when shared), keeping the seeds and draws of each together. Report descriptive 95% percentile intervals with 20,000 bootstrap replicates. Treat a small validation cohort, the archive's acquisition bias, a single potential and the finite harmonic criterion as limitations.

## Conditioning selection, 2026-12-14 14:24 UTC

Locked before scoring validation coefficients or evaluating any measured proposal. The unconditioned runs were launched first. Their results do not enter feature, model, budget, or hyperparameter selection.

The primary model is `scaled_vector` with the training seed 13. Its mean amplitude score was the best across the eight configurations on the five internal formula folds and three training seeds. It adds the signed subspace vectors and all six invariant channels. The direction change in development is uncertain. The simpler `scaled` variant had very similar scores, so the data do not demonstrate an advantage for the vector readout itself. The secondary cost ablation `scaled_mix` measures a single signed pair per selected set. It gave a good total RMS score but somewhat worse allocation and absolute orientation. Report it separately from the primary. Checkpoint hashes are in `models/SHA256SUMS`.

Report the official scheduled and archive scores for all variants, using the v1.0 option of 512 common draws, with production seed 13 primary. Run the prespecified physical comparison on the labeled cohort and repeat seeds if feasible. Use additional time first to check generalization on validation parents without an archived stable daughter, then to investigate mechanisms and compute tradeoffs. Any extra physical results beyond the labeled seed-29 comparison are secondary and exploratory.

## Secondary controls, 2026-12-14 14:27 UTC

For a paired decomposition evaluate the energy in each mapped cell on a 2×2 combination of the v1 and conditioned proposal RMS and unit soft-field direction. Preserve the transverse source and mass centering. Reapply the v1 peak limit, recording any reduction. This is a post-generation diagnostic and never selects draws. Use the original starts unchanged for physical qualification.

The separate `unsolved` cohort includes the 102 validation ledger records with state `no_stable_daughter`, without filtering on proposed outputs. The seed-29 plan has the same Portfolio settings as the labeled comparison. Compare with the full fixed-cell protocol, tracking unresolved calls explicitly. Keep a separate report because this cohort was selected by the prior data collection.

## Exploratory zero-force control, 2026-12-14 14:41 UTC

Learn the two parallel response features of the scalar ablation from the archived single-eigenspace **training** paths. Predict them from v1 mode inputs, without a live TACE force call or a fitted target-radius model. Compare to the measured and zero-input versions of the same frozen scalar checkpoint. Use the same internal train-formula splits to assess transfer to newly acquired modes. This control was added after the first scheduled diagnostics. It does not replace the primary checkpoint or change its evaluation.

## Secondary endpoint checks and execution, 2026-12-14 14:48 UTC

Keep every official v1.0 endpoint decision unchanged. As a sensitivity analysis, follow the fractional-coordinate off-grid check from `../03_model_design/experiments/selector/OFFGRID.md` on **strict final representatives only**, after v1 replay. Reuse the stored signed forces and both force cells. Use seed-29 scrambled Sobol (512), near-Γ steps 1/64, 1/128 and 1/256 along 13 axes and the half-step neighborhoods of the two 32³ extrema. Report negatives and crossings of the −0.10 THz floor separately. This endpoint audit adds CPU time, zero force evaluations, and no path back to generation.

The first physical seed has one process per arm, on matching RTX 5090s. For the remaining budgets, interleave the two arms by parent, switching their order each time. Use ascending SHA-256 of `joint-physical-v1/<seed>/<parent_id>` for ordering, independent of all observed outcomes. When split across workers, take alternate parents of this fixed list. The goal is to evaluate every parent in each cohort. If hardware or time prevents completion, any partial comparison will identify its prefix, paths and missing endpoints explicitly.

## Exploratory amplitude-only reference, 2026-12-14 14:55 UTC

On the training scans an analytical quartic extrapolation from the second signed pair classified the sign of the energy change correctly on 94.4% of directions at twice that radius. This motivates a fixed, untrained comparison. This addition follows the scheduled and archive diagnostics, after the first physical parents began. It cannot select the primary model or replace its comparison.

Retain the original v1.0 network, eight evaluations, direction (including sign), selector and source. Take one unrelaxed force pair along its **decoded soft direction** per draw. Use the same 0.075 Å RMS and 0.15 Å site bounds as the static probes. Subtract the parent residual force. Fit the projected force per site as `s r + b r² + c r³`, with `s` given by the existing parent IFCs. Choose the first positive radius at which the fitted force turns inward, limited by v1.0's RMS and peak caps. If absent, use the caps. Solve directly with no additional evaluations. Preserve the transverse field. This is a separate readout control, outside the conditional velocity. No iterative relaxation, mid-generation phonons or energy-based rejection. Compare the same seed-29 labeled portfolio, and perform full physical evaluation if the prespecified studies leave enough resources.

## Paired trajectory diagnostic, 2026-12-14 15:08 UTC

As a secondary analysis, use the stored trajectories after endpoint replay to measure actual motion and alignment in the generation cell. Include all attempts in path length, initial force and step summaries. For a common geometric reference, require strict draws in both arms, matching group representatives and final site-aligned, mass-centered Cartesian fields within 0.02 Å RMS. Use the mean of the two unwrapped fields as the shared endpoint. Compare both starts against it in full Cartesian space and after mass projection into the selected modes. Omit angles for norms below 10⁻⁶ Å. This conditional subset is selected by both endpoint outcomes and cannot estimate the unconditional yield. It adds no force evaluations.

## Resource order for secondary arms, 2026-12-14 15:34 UTC

The full learned model and shipped baseline have first priority for all three labeled seeds and the seed-29 cohort with no previous daughter. Use remaining GPU time for the seed-29 quartic and mixed controls on the 34 labeled parents. If feasible, replicate these two controls on the same labeled seeds 47 and 83. The order within the extra controls is quartic first to isolate radius at fixed direction, then mixed to reduce proposal cost. This choice reflects their probe counts and starting-energy diagnostics, before any physical results from these control models. Do not change the primary comparison. Only complete, paired budgets count in the full-cohort comparisons.

## Complementarity across independent budgets, 2026-12-14 16:53 UTC

As an exploratory analysis of the completed replicate studies, ask whether a second four-draw conditioned portfolio adds more distinct strict minima than another independent v1.0 portfolio. The common first portfolio is v1.0. Use every ordered pair of **different** study seeds among 29, 47 and 83. Match both alternatives exactly for the second seed. Deduplicate against the first portfolio in its original order. Charge all second-budget work even on parents already solved, including any redundant final measurements. Average over the six orders, clustering the same formulas across all orders. These are arithmetic combinations of the already scheduled studies. There is no new sampler, decision based on first-budget outcomes, early stopping or intermediate phonon feedback. This exercise was added while primary endpoint calculations were in progress. It cannot alter the primary result or the chosen model.

## Physical ray sensitivity, 2026-12-14 17:04 UTC

As an exploratory robustness check, repeat the two projected validation diagnostics with the frozen seed-13 primary weights and three alternative ambient fields, using consecutive seeds 78198, 78199 and 78200. Change only the rays of rank greater than one. The two signs span the same physical line at rank one, so reuse their earlier measurements. Keep every label, selection, source and score setting fixed. Report the full range of scores, including the production field, plus results on views affected by the change. Do not select an ambient field on validation, change a sealed proposal or replace any endpoint calculation. Charge the extra diagnostic force queries separately.

## Character of off-grid negatives, 2026-12-14 17:25 UTC

The primary off-grid audit found small negative frequencies near Γ in both arms. As a post hoc diagnostic, revisit only the worst sampled point of each flagged strict endpoint, using both original stored force cells. Measure the mass-weighted overlap of the lowest branch with the three rigid translations in Phonopy's eigenvector convention. Average over a degenerate lowest multiplet within 10⁻⁶ THz. Check whether the second cell also has a negative at that same wavevector. Keep the original outcome, signs and zero-force audit unchanged. This analysis cannot distinguish a physical instability from finite-cell or numerical error.

## Optional repeatability and zero-query comparisons, 2026-12-14 18:54 UTC

The published and fresh v1 seed-29 runs agree on strict draw status in the historical subset but differ by one distinct group. If time remains **after** the full learned model, previously unsuccessful cohort, quartic and mixed comparisons, repeat the 34-parent seed-29 physical experiment on the sealed masked control. All 136 masked starts are bitwise equal to the shipped model's starts. This is an exploratory null comparison for numerical variability of fresh relaxations and endpoint grouping. Keep complete independent force records and the same four-draw grouping. Do not adjust primary counts using this control.

The next priority is the already sealed zero-query scalar estimator on the same seed-29 cohort. It measures whether a low-cost scan-derived predictor survives physical evaluation. It remains exploratory regardless of outcome. If enough time remains for another complete pair of studies, repeat the previously unsuccessful cohort with the next study seed 47. No test evaluation or changes to the generation policy.

## Mechanism controls, 2026-12-15 01:15 UTC

After the main labeled and prior-miss studies, assess two simpler explanations of the amplitude change. First, fit one common scale for the decoded v1 coefficients on 64-draw out-of-fold training predictions. Search exp(j/20) for integer j from −14 to +14, minimizing the unbounded amplitude energy score, with equal weight per parent and training seed. Evaluate the fixed scale on the existing 512-draw validation coefficient views at training seed 13. Keep the original v1 readout caps for bounded diagnostics. Second, hold the six invariant inputs as an unordered set within each multi-mode view. Cyclically shift them through all nonidentity offsets and average the resulting scores. Compare with the correct assignment in both the scaled invariant refit and the primary network with its vector axes disabled. This avoids moving vector coordinates between incompatible blocks. Use the same 512 validation sources. This is an out-of-distribution perturbation and an exploratory diagnostic of mode-specific information. Neither calculation defines new physical runs or uses new force evaluations.

Use the same geometric references as in the paired trajectory analysis to compare the original and rescaled v1, conditioned, mixed and quartic starting soft fields. Only the labeled cohort has the two extra control proposals. Quantify unavoidable error due to the RMS bound and the best attainable errors on the fixed v1 ray under both caps, given the final displacement. These bounds use the endpoint only in retrospective scoring. Selection requires paired, aligned v1 and primary strict successes. Other controls need not have relaxed to this group. The comparison cannot estimate the yield of a scale-adjusted sampler.

## Separate single-proposal check, 2026-12-15 02:39 UTC

Pusher has a different schedule when the requested number of proposals is one. A four-draw Portfolio anchors its first draw. The single-draw Portfolio uses its learned distribution directly. To check the literal single-proposal use case, use fresh runs with `samples=1` for both v1.0 and the original conditioned model, holding every other setting fixed. Include all 34 labeled validation parents, first seed 29 then seeds 47 and 83 if resources allow. Do not reuse a member of a four-draw budget or pool the two schedules. One draw still receives one final relaxation and the same endpoint protocol. The number of strict minima equals the number of successful parents in each such budget. This additional comparison follows the other studies in priority. It cannot affect model choice. The rationale is the distinction between one generation pass and one proposed structure.

## Final scope, 2026-12-15 03:53 UTC

Close the study with the three quartic budgets and the three paired one-proposal budgets on the labeled validation cohort. Supersede the optional physical runs for the mixed, masked and estimated models and the extra prior-miss seed. Retain their completed diagnostics. Publish the original training-selected `scaled_vector` fit as the v1.1 candidate. Keep the integration recommendation separate from model selection. Report any substantial, reproducible improvement in cost or distinct strict minima before considering any expansion of the study.
