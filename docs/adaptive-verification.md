# Adaptive daughter verification

These are Worker 16's measurements on a v1.3 checkout with only the adaptive change. See the [v1.4 comparison](release-1.4.md) for results with all three changes enabled.

The adaptive check preserved strict and tolerance-only membership for all 404 archived daughter groups. Eight fresh pairs of complete CLI runs took **19.48% less wall time** in total. Two pairs produced different relaxed endpoints and strict outcomes. The six pairs with matching groups, sizes and outcomes took **10.64% less time**.

## What can stop after 3³

New daughter evaluations run [the same qualification code](../pusher/mesh.py) after the 3³ measurement and again after 4³ if needed. LowK requests signed forces one cell at a time, so an early exit avoids the entire 4³ calculation. The unbatched path follows the same rule. Parent screening, selection, relaxation, primitive reduction, grouping and representative ranking are unchanged.

The 3³ cell vetoes qualification if any of these tests fails.

- The three rigid translations at Γ must be identifiable.
- The maximum baseline force must be at most 0.001 eV/Å.
- The 32³ minimum must be at least −0.10 THz. The 16³ minimum must be on the same side of this floor.
- When either minimum is negative, the 32³ minimum must lie within 0.02 THz of the 16³ minimum, including the endpoints. Two nonnegative minima can differ by more than this.

Each condition is necessary for the original two-cell acceptance. Pusher tests unrounded measurements. A candidate that could qualify proceeds to 4³, including a potential tolerance-only result. All original checks still apply, including agreement of the two 32³ minima within 0.02 THz and independent direct replay. Strict credit requires qualification and four nonnegative minima. LowK still withholds a result if direct replay cannot identify the three rigid translations at Γ.

## Reading and checking evidence

New evaluations store `daughter_verification` as `adaptive_fc3_v1` in `evaluation/inputs.json`, the evaluation summary and the report. The parent and force identities retain the v1.3 physics digest. An evaluation started under the old schedule continues under that schedule. A proposals-only run adopts the schedule in effect when evaluation starts.

A veto records `skipped_force_cells` as `[4]` in the verification receipt and group, alongside the reason. The group lists `force_cells` as `[3]`. The report charges only the collected cells. The CLI marks the representative as **3³ veto** and leaves unmeasured frequencies blank. A measured veto retains two minima and a dispersion plot labeled with the 3³ lattice. A Γ failure retains its diagnostic.

Replay checks the measured cell against the signed forces, including the recorded extrema for a rejection. An incomplete pair can never qualify. Replay rejects an unmarked one-cell measurement or a marked skip that the 3³ evidence cannot justify. A veto says nothing about whether 4³ would have confirmed the same diagnosis. In particular, a 3³ instability can conceal a two-cell conflict.

## Fixed-evidence comparison

We used the `14_compare_supercell` archive for release commit `5695ca2a43abe1efcdbe3608b49e1c405ee0c43a`. The [audit](../experiments/adaptive_audit.py) produced [these aggregate counts](evidence/adaptive-audit.json). It checks the original receipt hashes and the decisions on all 3,705 parent records, including 19 relaxation failures and 26 inconclusive screens. The parent gate retained 2,549 admissions. These are screening decisions before any additional direct replay stop.

For each of 404 distinct daughter representatives, the audit makes archived force data available to the production verifier only when requested. The verifier checks the force digests and reads the original mesh measurements. The audit replays each early rejection from the 3³ signed forces. On the two-cell path it checks for identical measurements and decisions and uses the archived direct replay, including ambiguous translations. It compares each group with the recorded baseline and the study's adaptive prediction.

| Outcome | Original | Adaptive | Groups affected |
| --- | ---: | ---: | ---: |
| Strict | 158 | 158 | 0 |
| Tolerance only | 5 | 5 | 0 |
| Rejected | 241 | 241 | 0 |
| 4³ calculations required | 404 | 189 | 215 avoided |

**33 rejected groups changed diagnosis.** Of the original cell conflicts, 27 became 3³ instability vetoes and four became inconclusive. Two other inconclusive groups became 3³ instability vetoes. No accepted group changed. This equivalence assumes the same representatives and measurements.

## End-to-end benchmark

| Fresh runs | Original wall time | Adaptive wall time | Speedup | Time saved |
| --- | ---: | ---: | ---: | ---: |
| All eight pairs | 520.491 s | 419.098 s | 1.242× | 19.48% |
| Six pairs with matching groups, site counts and outcomes | 303.665 s | 271.360 s | 1.119× | 10.64% |

Each arm admitted six parents, proposed 24 draws and measured 12 representatives. Every parent used both cells. The adaptive runs skipped seven daughter 4³ calculations and completed five. The original runs returned two strict groups, the adaptive runs four. Neither returned a tolerance-only group. Applying the gate to each original run's own saved evidence preserved all 12 decisions on strict and tolerance-only membership. All 16 run directories passed independent CPU replay, resume and manifest checks.

Speedup divides summed original wall time by summed adaptive time. The second row is a post-run sensitivity check matching draw membership, original and verification site counts, and strict, tolerance-only or rejected classification. The two withheld parents remain in both rows. The [individual clocks and groups](adaptive-timings.csv) show how much the result depends on case mix. Two cases, mp-977128 and mp-1187004, saved 35.68 and 67.27 seconds respectively. The other six together took 1.56 seconds longer. Each input ran once per arm on a shared host. These measurements include differences in relaxation and system load, and the small panel cannot establish a general speedup.

The [benchmark](../experiments/adaptive_benchmark.py) compares the original v1.3 checkout with the adaptive checkout on one GeForce RTX 5090. It uses the first eight uninterrupted cases in the study's release order whose historical runtime was under 110 seconds. This selects shorter jobs, including two withheld parents. Every case counts. A separate warm-up on mp-1224680 is excluded.

Each measurement starts a fresh process and output directory from the original raw VASP input. The external monotonic clock spans process startup through exit, including imports, loading cached TACE weights, parent relaxation, screening, proposals, daughter relaxation, grouping, verification with built-in replay, plots and file export. Runs use four LowK draws, 48 sites, study seed 29 with the same parent ID, two Torch threads and offline mode. Runs are serial. The first block of four parents runs original then adaptive, and the second runs adaptive then original. Independent CPU checks after export are outside the timed interval.

### Why fresh outcomes can differ

The benchmark uses identical plans in each pair. Independent float32 GPU runs can produce different inputs to daughter verification. The following examples use one-based draw numbers and full-precision decisions, with frequencies rounded for display.

- **mp-1096718, draw 002.** The original run reached P1 after 85 relaxation updates and measured −0.3224 THz on the 3³ cell. The adaptive run reached P2/m after 270 updates. Both of its force cells passed, with a lowest frequency of +0.1112 THz. The two runs had already diverged before the first daughter phonon measurement.
- **mp-1187004, draw 004.** Both runs reached Cm and evaluated both cells. The original run's 32³ minima were +0.0641 and +0.1003 THz. Their gap exceeded 0.02 THz, giving an inconclusive result. The adaptive run's +0.0831 and +0.1002 THz agreed within tolerance and earned strict credit. The relaxed structure digests differed.

### Reproduction

Use the pinned Python environment, cached TACE weights and one visible GPU. The archive check requires the sibling evidence directories in the study's source manifest. The timing script requires an unmodified v1.3 checkout, the raw input tree and a new output directory. Its candidate arm uses the running checkout. Running from v1.4 also enables mesh reuse and the hardware safeguards. On Sartre use a bounded queue and an independent account-memory watchdog, as specified in the study's `AGENTS.md`.

```bash
python -m unittest tests.test_adaptive -v
python -m experiments.adaptive_audit ../14_compare_supercell
python -m experiments.adaptive_benchmark ../13_polish_cli ../98_publish/data/fresh results/paired
```

Use `--steps 5` on a completed benchmark to run only the CPU audit and regenerate `timings.csv`. It compares the paired plans, verifies the exports and raw evidence, checks resume and reapplies the adaptive schedule to each run's own frozen measurements. The CSV's `groups` column lists each group's zero-based draw indices, original sites, verification sites and classification. `skipped` is the actual count, and `vetoes_on_fixed_evidence` also identifies the vetoes that the original run's measurements would have triggered.
