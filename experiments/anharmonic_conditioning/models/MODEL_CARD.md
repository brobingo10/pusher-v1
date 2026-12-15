# Pusher v1.1 anharmonic candidate

**[Download the checkpoint](joint-pes.pt)** · [Version manifest](v1.1.json) · [Checksums](SHA256SUMS) · [Matched validation](../RESULTS.md) · [Solver integration](../INTEGRATION.md)

Use this candidate to generate starting displacements from a screened saddle with soft phonon modes. It supports fixed-lattice searches under the Pusher v1.0 force model and Portfolio selector. Keep v1.0 as the production default. The best training-fold amplitude score has yet to translate into a reliable advantage in verified minima per unit of work.

## Run the published weights

Check out `anharmonic-conditioning` in `brobingo10/pusher-v1`. Complete the [upstream installation](../../../README.md#install), including the separate TACE download. From the repository root run

```bash
cd experiments/anharmonic_conditioning
(cd models && sha256sum --check SHA256SUMS)
CUDA_VISIBLE_DEVICES='' ./run -m anharmonic.sampling --model v1.1 \
  --parent ../../examples/mp-1256 --device cpu --samples 4 \
  --seed 938678763914205859 --out results/hoga2
```

This reads the screened HoGa₂ example and writes unrelaxed proposals, their coefficients and a sampling receipt. Set `--samples 1` and use a fresh output path for a single proposal. The Portfolio selection distribution changes with this setting. Use the [separate final evaluation](../README.md#generate-from-an-already-screened-parent) to qualify daughters. Neither generation nor unit testing requires a training release.

The Python entry point is `anharmonic.sampling.published_checkpoint("v1.1")`. The loader checks the weight digest, model schema, selector identity, potential, release, training settings and solver configuration. This checkpoint needs `ConditionedSession`. The stock v1.0 checkpoint loader has a different schema.

## Model selection and cost

- The `scaled_vector` variant had the lowest [amplitude energy score on training formula folds](../reports/development.json), 0.6723 against 0.7353 for v1.0, averaged over three training seeds. Training used 543 pairs and 399 expanded views from 351 parents. The full fit has 59,308 velocity parameters and used seed 13 for 50 epochs. See its [training record](../reports/training.csv).
- For each new mode selection, frozen TACE evaluates two signed geometries per selected eigenspace. The model subtracts the mapped harmonic response and parent force. Six scalar channels and two vector contributions enter the velocity. All eight Euler steps reuse this information. No phonons are evaluated at intermediate structures.
- In 408 matched proposals on 34 labeled validation parents the additional cost was 1,820 force evaluations on 44,308 atoms. The warm GPU sampler took 3.09 times as long as v1.0. Including relaxations, failures and endpoint checks, each distinct grid-strict minimum cost 1,052 force calls versus 1,046 for v1.0. The paired ratio was 1.005 with a 95% interval of 0.932 to 1.081.
- In the same budgets, 287 starts improved on the parent by over 1 meV/atom versus 257 for v1.0. Counting each four-proposal budget separately yielded 116 versus 117 distinct strict minima. See the [cost table](../reports/overview.csv) for separate budgets, deduplicated discoveries and other cohorts.

With a single proposal per parent, v1.1 found 44 strict minima in 102 matched budgets, compared with 47 for v1.0. Each cost about 607 versus 565 force evaluations. Across seeds every distinct v1.1 minimum in this comparison also appeared in the v1.0 results. On a separate cohort of 102 parents with no previous stable daughter, four proposals yielded 20 strict minima versus 16 for v1.0. That one-seed improvement remains uncertain. See [single proposals](../CONTROLS.md#one-proposal-per-parent) and [prior misses](../PRIOR_MISSES.md).

## Limits

Only train and validation were used. The parent-only validation amplitude estimate remains uncertain and projected direction gains were small. Other variants sometimes scored better on validation diagnostics. Only this learned alternative has the full matched daughter comparisons. Its selection predates validation results. The [quartic control](../CONTROLS.md) directly adjusts a v1.0 displacement and has no trainable weights.

Mesh-strict results require nonnegative retained frequencies on all four v1.0 endpoint grids. Some had negative frequencies at additional sampled points. Results apply to fixed cells under the pinned TACE potential. They do not establish continuous-zone, first-principles or finite-temperature stability.

The [provenance record](../reports/provenance.json) and [attribution](../NOTICE.md) describe the frozen dependencies, release identity and licenses. The training probe supplement is optional for inference.
