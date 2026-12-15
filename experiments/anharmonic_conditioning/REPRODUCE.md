# Reproducing the experiments

For inference follow the [model card](models/MODEL_CARD.md). The [portable checks](#portable-evidence) need only the files on this branch and Python. For full experimental reproduction, use a fresh checkout and run the commands here from `experiments/anharmonic_conditioning`.

1. Install [Pusher v1.0](../../README.md#install) at the repository root. The base commit is `1644c005bb00a59c08bea3c72e21b19f5a42a2da`. The wrapper locates the root and its `.venv` automatically. It also supports a standalone directory beside `00_integration`. To use a different installation set `PUSHER_HOME`, `PUSHER_PYTHON` and `TACE_CHECKPOINT` to absolute paths.
2. Set `PUSHER_RELEASE` to the absolute path of the original `6345bb63e6f7f31c` release. By default the wrapper uses `02_dataset_creation/releases/6345bb63e6f7f31c` beside the v1 checkout. The raw inputs are external. See [notices](NOTICE.md) for sources.
3. Use a disposable checkout for refitting or reanalysis. These steps write new checkpoints and reports under the same names as the published artifacts. Keep the published checkout for comparison. For matched inference and physical evaluation with the published weights, skip directly to [seal the matched proposals](#seal-the-matched-proposals).

CUDA runs used RTX 5090s, Python 3.12, PyTorch 2.10.0+cu128, disabled TF32 and the v1 pinned models. Force evaluations during generation use native gradients. Relaxation and endpoint measurements use the original fused OpenEquivariance calculator. Choose the physical GPU through `CUDA_VISIBLE_DEVICES` and pass `--device cuda:0` inside the restricted process. A CPU can run proposals from a screened parent, coefficient scores, analysis and endpoint replay.

Plans, receipts and checkpoints are bound to their inputs. Existing receipts resume their original computation. Use only `train` and `validation`. The code never requests a test dataset.

## Development

```bash
./run -m anharmonic.scans
./run -m anharmonic.audit_probes --device cuda:0
./run -m anharmonic.cache --out results/train.pt --mixed \
  --check-v1 ../../results/joint-cache.pt
./run -m anharmonic.train
./run -m anharmonic.development
./run -m anharmonic.bank
(cd features && sha256sum train-probes.pt > SHA256SUMS)
```

If the original training cache is unavailable, omit the optional `--check-v1` comparison. Training still recomputes every feature. The default matrix is eight variants, three initialization seeds and six fits per combination (five internal folds and one full). The code automatically checks that the seed-13 CUDA masked fit is identical to the production weights. Training plans, loss curves, fold diagnostics and model hashes are under `results/training/`.

The following commands create the inference files and the exploratory scan-based estimator in a fresh run. Use `--checkpoint` to load local refits. By default, the versioned loader and publication checker require an exact match to the published digest in `models/v1.1.json`. A new archive can differ at the byte level even when the parameter tensors agree.

```bash
mkdir -p models
cp results/training/s13/full/scaled_vector/final.pt models/joint-pes.pt
cp results/training/s13/full/scaled_mix/final.pt models/joint-pes-mixed.pt
cp results/training/s13/full/scalar/final.pt models/joint-pes-scalar.pt
cp results/training/s13/full/masked/final.pt models/joint-pes-masked.pt
cp results/training/s13/full/scaled/final.pt models/joint-pes-scaled.pt
cp results/training/s13/full/invariant/final.pt models/joint-pes-invariant.pt
cp results/training/s13/full/vector/final.pt models/joint-pes-vector.pt
cp results/training/s13/full/mixed/final.pt models/joint-pes-unscaled-mix.pt
./run -m anharmonic.scan_data
./run -m anharmonic.distill
(cd models && sha256sum joint-pes*.pt v1.1.json > SHA256SUMS)
```

## Held-out coefficient comparisons

```bash
for view in scheduled archive
do
  ./run -m anharmonic.cache --device cpu --mixed --split validation \
    --view "$view" --out "results/val-$view.pt"
  ./run -m anharmonic.score --view "$view" --cache "results/val-$view.pt" \
    --estimator models/joint-pes-estimated.pt
done
./run -m anharmonic.robustness
CUDA_VISIBLE_DEVICES='' ./run -m anharmonic.orientations
CUDA_VISIBLE_DEVICES='' ./run -m anharmonic.mechanism fit
CUDA_VISIBLE_DEVICES='' ./run -m anharmonic.mechanism evaluate
```

The scorer verifies the official v1.0 scores from `../../docs/evidence` on the primary seed. The [scores](reports/coefficients/scores.csv) include training-seed aggregation and fitted-weight controls. The scorer also writes per-view records locally. The optional orientation check changes physical probe lines within higher-rank blocks using three fixed alternative random fields. It reuses the original weights and sources, records the extra work separately and leaves the main caches unchanged.

The two mechanism commands first fit a common radius multiplier on the training formula folds. They then compare that adjustment and a cyclic reassignment of the measured invariants with the original held-out scores. The study used these commands after the primary physical comparison. They generate no proposals and use no new force evaluations.

## Seal the matched proposals

```bash
./run -m anharmonic.propose --out results/labeled/v1 --seeds 29 47 83
./run -m anharmonic.propose --out results/labeled/pes --seeds 29 47 83 \
  --match results/labeled/v1 --checkpoint models/joint-pes.pt
./run -m anharmonic.propose --out results/controls/masked --seeds 29 \
  --match results/labeled/v1 --checkpoint models/joint-pes-masked.pt
./run -m anharmonic.propose --out results/labeled/mixed --seeds 29 47 83 \
  --match results/labeled/v1 --checkpoint models/joint-pes-mixed.pt
./run -m anharmonic.propose --out results/labeled/estimated --seeds 29 \
  --match results/labeled/v1 --checkpoint models/joint-pes-estimated.pt
./run -m anharmonic.propose --out results/labeled/quartic --seeds 29 47 83 \
  --match results/labeled/v1 --quartic --probe-batch-size 1
./run -m anharmonic.propose --cohort unsolved --out results/unsolved/v1 --seeds 29
./run -m anharmonic.propose --cohort unsolved --out results/unsolved/pes --seeds 29 \
  --match results/unsolved/v1 --checkpoint models/joint-pes.pt --probe-batch-size 1
```

The preceding commands use four draws per parent. Seal the single-proposal schedule independently.

```bash
./run -m anharmonic.propose --cohort labeled --samples 1 \
  --out results/single/v1 --seeds 29 47 83
./run -m anharmonic.propose --cohort labeled --samples 1 \
  --out results/single/pes --seeds 29 47 83 \
  --match results/single/v1 --checkpoint models/joint-pes.pt
```

All schedules use the shipped Portfolio checkpoint, a 48-site limit, temperature 1 and diversity 1. Study seeds are converted with the original `parent_seed`. The two cohorts are separate throughout. Matching checks include the exact source field, mode IDs and probabilities, parent mapping, basis, seed, signed source amplitudes and projected source. [propose.py](anharmonic/propose.py) stops on a mismatch.

## Separate starting-point diagnostics

```bash
./run -m anharmonic.portfolio
./run -m anharmonic.decompose
./run -m anharmonic.starts --decomposition reports
for arm in mixed estimated quartic
do
  ./run -m anharmonic.portfolio --arm "$arm" --seeds 29 --out "reports/portfolio-$arm.json"
  ./run -m anharmonic.decompose --arm "$arm" --seeds 29 \
    --out "results/$arm-decomposition" --report "reports/$arm"
  ./run -m anharmonic.starts --arm "$arm" --seeds 29 --decomposition "reports/$arm" \
    --report "reports/starts-$arm.json"
done
for arm in quartic mixed
do
  ./run -m anharmonic.decompose --arm "$arm" --seeds 47 83 \
    --out "results/$arm-decomposition" --report "reports/$arm"
  ./run -m anharmonic.starts --arm "$arm" --decomposition "reports/$arm" \
    --report "reports/starts-$arm-all.json"
  ./run -m anharmonic.portfolio --arm "$arm" --out "reports/portfolio-$arm-all.json"
done
./run -m anharmonic.decompose --root results/unsolved --seeds 29 \
  --out results/unsolved-decomposition --report reports/unsolved
./run -m anharmonic.starts --root results/unsolved --cohort unsolved --seeds 29 \
  --decomposition reports/unsolved --report reports/starts-unsolved.json
CUDA_VISIBLE_DEVICES='' ./run -m anharmonic.radii
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 ./run -m anharmonic.benchmark
./run -m anharmonic.benchmark --device cuda:0 --threads 2 \
  --arms v1 no_probes pes mixed estimated quartic \
  --cache results/benchmark-gpu --report reports/benchmark-gpu.json
```

The key `pes` inside a decomposition table always means that table's alternative. The file-level `arm` identifies which conditioning was used. These measurements never modify a proposal. The timing benchmark warms the models on the same example, rotates order by parent and times only the sampler.

## Final relaxations and harmonic qualification

The core evaluation below is intentionally expensive. It operates only on sealed runs. The first launch used separate GPUs for the two seed-29 arms. Subsequent matched pairs are interleaved by parent. Run the commands sequentially on one GPU or use disjoint `--shard 0 2` and `--shard 1 2` options on paired commands in separate GPU processes. Reissue the same command to resume. The `--cpu-only` flag completes replay on already staged folders.

```bash
./run -m anharmonic.physical results/labeled/v1/s29
./run -m anharmonic.physical results/labeled/pes/s29
./run -m anharmonic.analysis --out reports/physical-s29
./run -m anharmonic.history
./run -m anharmonic.sensitivity --report reports/physical-s29
./run -m anharmonic.character --report reports/physical-s29
./run -m anharmonic.paths --report reports/physical-s29
./run -m anharmonic.catalog --report reports/physical-s29
./run -m anharmonic.physical --paired \
  results/labeled/v1/s47 results/labeled/pes/s47 \
  results/labeled/v1/s83 results/labeled/pes/s83
./run -m anharmonic.analysis --seeds 29 47 83 --out reports/labeled
./run -m anharmonic.sensitivity --report reports/labeled
./run -m anharmonic.character --report reports/labeled
./run -m anharmonic.paths --report reports/labeled
./run -m anharmonic.catalog --report reports/labeled
./run -m anharmonic.discovery --report reports/labeled
./run -m anharmonic.physical --paired results/unsolved/v1/s29 results/unsolved/pes/s29
./run -m anharmonic.analysis --root results/unsolved --cohort unsolved --out reports/physical-unsolved
./run -m anharmonic.sensitivity --root results/unsolved --report reports/physical-unsolved
./run -m anharmonic.character --root results/unsolved --report reports/physical-unsolved
./run -m anharmonic.paths --root results/unsolved --report reports/physical-unsolved
./run -m anharmonic.catalog --root results/unsolved --report reports/physical-unsolved
CUDA_VISIBLE_DEVICES='' ./run -m anharmonic.shared
```

The untrained quartic comparison reuses the original four-draw v1 measurements. Analyze seed 29 and the combined study from the same sealed runs.

```bash
./run -m anharmonic.physical results/labeled/quartic/s29 \
  results/labeled/quartic/s47 results/labeled/quartic/s83
./run -m anharmonic.analysis --arm quartic --out reports/physical-quartic
./run -m anharmonic.analysis --arm quartic --seeds 29 47 83 --out reports/quartic-all
for folder in reports/physical-quartic reports/quartic-all
do
  ./run -m anharmonic.paths --report "$folder"
  ./run -m anharmonic.sensitivity --report "$folder"
  ./run -m anharmonic.character --report "$folder"
  ./run -m anharmonic.catalog --report "$folder"
done
./run -m anharmonic.discovery --report reports/quartic-all
```

The single-proposal comparison uses a new baseline and the original learned candidate. Each arm requests one proposal from Portfolio for each parent and seed. Neither arm takes a subset of a four-draw portfolio.

```bash
./run -m anharmonic.physical --paired \
  results/single/v1/s29 results/single/pes/s29 \
  results/single/v1/s47 results/single/pes/s47 \
  results/single/v1/s83 results/single/pes/s83
./run -m anharmonic.analysis --root results/single --cohort labeled \
  --arm pes --samples 1 --seeds 29 47 83 --out reports/single
for stage in paths sensitivity character catalog discovery
do
  ./run -m "anharmonic.$stage" --root results/single --report reports/single
done
```

The mixed and estimated alternatives have coefficient or starting-point diagnostics only. The masked refit also has a bitwise equivalence check. No final physical measurements were made for these three controls.

Each analysis reads the actual force-call trace, rechecks plan and geometry bindings and writes a paired report, one record per attempt, a representative list with four frequencies, matched transitions and parent totals. `comparison.json` reports single-seed, repeated-budget and pooled-discovery quantities. The optional historical subset contains the 13 parents with multiple archived labels. The sensitivity report reuses the original endpoint arrays.

The `shared` analysis uses the training scale and both primary path reports. It also reads the sealed three-seed mixed and quartic starts. It never requires their outcomes. The geometry calculation writes `shared.csv` and `shared.json` beside each input path report.

Two processes in the prior-miss comparison were terminated before they finished. The last incomplete measurements were resumed on the other card, preserving the proposals, completed evaluations and original runtime settings. See [the interruption records](reports/physical-unsolved/interruptions.json). One single-proposal job stopped before writing a proposal or receipt. Its [interruption note](reports/single/proposal-interruption.json) records the unchanged plan and an upper bound on any unrecorded work. Resuming the same proposal command finished the remaining parents. An independent uninterrupted run should have no such records. The nominal work columns in [the per-parent costs](reports/physical-unsolved/parents.csv) exclude retries.

After sensitivity analysis, `catalog` exports `catalog.csv` and `daughters.zip` for each comparison. The ZIP includes the full-precision relaxed JSON, CIF, decision and replay summary per distinct strict representative. Extract locally and run `sha256sum --check SHA256SUMS` in the extracted directory. The catalog links one-to-one structure matches across arms. `discovery` uses all ordered pairs of distinct seeds to measure how many new minima a second budget of the same size adds beyond a common v1.0 budget.

Run `./run -m pusher verify results/labeled/pes/s29/mp-1095001` for a standalone v1 replay. Exact matching of archived trajectories is meaningful on stored evidence. Independent fresh fused calculations can take slightly different BFGS paths or select a different representative of the same group. Compare structures and physical outcomes, and keep every failed attempt.

## Audit and plot

```bash
CUDA_VISIBLE_DEVICES='' ./run -m anharmonic.audit --single-seeds 29 47 83
CUDA_VISIBLE_DEVICES='' ./run -m anharmonic.figures --physical
python3 -m anharmonic.review --full
python3 -m anharmonic.review --check --full
```

The audit checks the 144 training plans, original features, weight tensors, fit and cache hashes, mode selections, parent streams, masked proposals and probe charges. It writes [provenance](reports/provenance.json), [sampling costs](reports/sampling.csv) and [training records](reports/training.csv). Use the audit after reproducing training and proposals. When reviewing independent fits, add `--refit` to both review commands. This uses the training and proposal audit from that run in place of the published checkpoint digest. Both figures can be regenerated from the published summaries with the v1 environment. The full review additionally requires the locally regenerated daughter archives and checks each archived structure against the catalogs and its digests.

## Portable evidence

From this directory on the published branch, run

```bash
(cd models && sha256sum --check SHA256SUMS)
(cd features && sha256sum --check SHA256SUMS)
python3 -m anharmonic.review --check
```

The [portable checker](anharmonic/review.py) binds the v1.1 weights to the full fit and reported physical comparisons. It checks paired source seeds, mode IDs and sites, reconstructs nominal force work from attempts and representatives, reconciles costs and counts with per-parent records, checks catalog matches and verifies [overview.csv](reports/overview.csv). The check does not load Pusher, the raw release or TACE. The branch omits trajectories, signed force arrays, structure archives, diagnostic per-view arrays, raw data and training caches. Those are local products of the commands above. The published 823 KiB training supplement contains the conditioned tensors for [solver reuse](INTEGRATION.md).

The table contains one row per cohort, proposal budget, alternative and seed, plus combined rows for replicated comparisons. Counts treat budgets separately except the columns beginning with `deduplicated_`. The same four-draw v1 evidence is reused across alternatives. Avoid summing across rows. Suffixes `lo` and `hi` give the endpoints of paired 95% intervals.
