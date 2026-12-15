# Pusher v1.1 candidate for anharmonic conditioning

[**Use the v1.1 model**](models/MODEL_CARD.md) · [Checkpoint](models/joint-pes.pt) · [Version manifest](models/v1.1.json) · [Validation summary](RESULTS.md)

This directory is a standalone extension to [Pusher v1.0](../../README.md). The trained model measures small, signed force responses once per distinct selection and conditions the coefficient velocity at each step. The original eight-step solver, Portfolio selector, parent encoder, source noise, displacement limits and relaxation protocol are unchanged.

**Keep v1.0 as the production default.** The v1.1 candidate had the best training-fold amplitude score and produced more downhill starts. The measured benefits in direction depended on the subset of successful proposals. The extra force evaluations did not lead to a consistent gain in distinct grid-strict minima or cost per minimum.

| Validation comparison | Strict minima, v1.0 → alternative | Force evaluations per minimum, v1.0 → alternative |
| --- | ---: | ---: |
| v1.1 with four proposals | 117 → 116 | 1,046 → 1,052 |
| v1.1 with one proposal | 47 → 44 | 565 → 607 |
| Quartic correction to v1.0 with four proposals | 117 → 117 | 1,046 → 1,046 |
| v1.1 on prior misses with four proposals | 16 → 20 | 7,048 → 5,731 |

The first three rows use 34 labeled validation parents with three seeds. The final row uses 102 different parents with one seed. Counts deduplicate within each parent budget. The apparent cost saving on prior misses remains uncertain. [Full results and intervals](RESULTS.md#results-at-a-glance)

[Results and recommendation](RESULTS.md) · [Primary comparison](PRIMARY.md) · [Prior misses](PRIOR_MISSES.md) · [Controls](CONTROLS.md) · [Coefficient and start diagnostics](DIAGNOSTICS.md) · [Method and cost definitions](METHODS.md) · [Reproduce the study](REPRODUCE.md) · [Design decisions and timing](PROTOCOL.md) · [Solver integration](INTEGRATION.md)

The [comparison table](reports/overview.csv) includes cost ratios and intervals. The [labeled catalog](reports/labeled/catalog.csv) and [prior-miss catalog](reports/physical-unsolved/catalog.csv) include structure matches, all four mesh minima and supplementary off-grid flags. The [evaluation scripts](REPRODUCE.md#final-relaxations-and-harmonic-qualification) regenerate local full-precision structures, CIFs and verification summaries. Check the flags before reuse. A finite-grid result under TACE does not establish stability everywhere in the Brillouin zone.

## Generate from an already screened parent

On the `anharmonic-conditioning` branch, follow the [v1 installation instructions](../../README.md#install), including the pinned TACE-OAM-L weights. Run the commands below from `experiments/anharmonic_conditioning`. For a standalone copy beside `00_integration`, substitute `../00_integration/examples/mp-1256` for the parent path. The example uses the seed-29 validation stream for HoGa₂. The CLI takes the actual per-parent seed. It accepts a screened directory only.

```bash
./run -m anharmonic.sampling \
  --parent ../../examples/mp-1256 \
  --model v1.1 --samples 4 --seed 938678763914205859 \
  --device cuda:0 --out results/example
```

Use `--samples 1` for a single unanchored proposal under the original Portfolio schedule. Use `--device cpu` for CPU proposals or `--probe-batch-size 1` for a lower memory peak. The wrapper uses visible GPU 0 by default. Override `CUDA_VISIBLE_DEVICES`, `PUSHER_HOME`, `PUSHER_PYTHON` or `TACE_CHECKPOINT` as needed.

The output contains unrelaxed CIFs, the signed coefficients, probe counts and a sealed sampling receipt. **A proposed start is not a verified daughter.** Optional final qualification uses the stock v1 commands after all proposals are fixed.

```bash
./run -m pusher evaluate results/example --device cuda:0
./run -m pusher verify results/example
```

Use a fresh output path when changing a seed, device, model or batch size. The physical evidence is resumable within an unchanged plan.

## Models

| File in [models](models/) | Purpose | New force evaluations during generation |
| --- | --- | --- |
| [joint-pes.pt](models/joint-pes.pt) | v1.1 candidate with scaled invariants and covariant vectors | Two per selected eigenspace on a cache miss |
| [joint-pes-mixed.pt](models/joint-pes-mixed.pt) | One mixed ray for the entire set | Two per selection on a cache miss |
| [joint-pes-scalar.pt](models/joint-pes-scalar.pt) | Measured parallel responses only | Same as primary |
| [joint-pes-estimated.pt](models/joint-pes-estimated.pt) | Experimental prediction of the two scalar responses | Zero |
| [joint-pes-masked.pt](models/joint-pes-masked.pt) | Reproduction control trained with the branch disabled | Zero |

Additional seed-13 ablations are `joint-pes-scaled.pt` (scaled invariants), `joint-pes-invariant.pt`, `joint-pes-vector.pt` and `joint-pes-unscaled-mix.pt`. The [training supplement](features/train-probes.pt) attaches the measured banks to the exact v1 cache for future solver training.

All checkpoints use the same training seed as v1.0. Each file contains a small velocity checkpoint and its provenance. The frozen TACE weights and selector stay in the v1 checkout. Use `--checkpoint models/<filename>` in place of `--model v1.1` to run a control. The official baseline in this study is the **shipped** joint flow. The optional quartic readout in [radial.py](anharmonic/radial.py) uses that shipped checkpoint directly.

## Checks and evidence

```bash
(cd models && sha256sum --check SHA256SUMS)
(cd features && sha256sum --check SHA256SUMS)
python3 -m anharmonic.review --check
./run -m unittest discover -s tests -v
PUSHER_LIVE=1 CUDA_VISIBLE_DEVICES='' ./run -m unittest discover -s tests -v
```

The last command includes the real CPU encoder and selector on the screened example. [Reports](reports/) hold reviewable scores, paired statistics and per-parent records. A full local rerun writes the larger training caches, sealed proposals, trajectories, force records and replay files under `results/`. See [portable evidence](REPRODUCE.md#portable-evidence) for the offline checks. [Attribution](NOTICE.md) covers the underlying weights, structures and existing implementations.
