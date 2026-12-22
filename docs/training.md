# Training and reproduction for v1.0

Use the [locked installation](../README.md#quick-start), a fresh output directory per experiment and a fixed snapshot. Commands assume the checkout is beside the dataset worker's directory. Replace the snapshot path if the collection lives elsewhere.

## Data and checkpoints

The full release lives in the dataset workspace. This repository contains the production weights and a [small training ZIP](../examples/training.zip). The ZIP has six training pairs from mp-89, mp-2647103 and mp-1227075 and one validation pair from mp-1172831. A short example for testing the original joint trainer follows. Its scores cannot be compared with the full study.

```bash
pusher train --snapshot examples/training.zip --device cpu --epochs 2 --out results/toy
pusher score --snapshot examples/training.zip --checkpoints results/toy/final.pt --out results/toy-score
```


The v1.0 data identity is `6345bb63e6f7f31c`. The [snapshot reader](../pusher_model/training_data.py) pins the manifest, index and physical settings. Verify the local release from its directory with these digests.

```text
dabf43432f77202a8622a087268860bd4d90dbc9843584ef1d112d71a99efc70  manifest.json
29302f979ffbc7cd16db6ad04692f753c0415de0d580b488b725ff840487c125  pairs.jsonl
```

| Split | Pairs | Parents | Parents with multiple labels |
| --- | ---: | ---: | ---: |
| Train | 543 | 351 | 134 |
| Validation | 53 | 34 | 13 |
| Test, metadata only | 41 | 29 | 9 |

Pusher reads the verified pair index, including qualified targets inside the negative tolerance. It reconstructs the exact supercell, checks species order, lattice, target digest and qualification, and removes the mass-weighted translation from the minimum-image displacement. Avoid converting the archive to rounded CIFs.

## Fit Portfolio and the joint flow

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
snapshot=../02_dataset_creation/releases/6345bb63e6f7f31c
OMP_NUM_THREADS=1 pusher train-selector --snapshot "$snapshot" --workers 4 \
    --cache results/observations.jsonl.gz --out results/selector
pusher train --snapshot "$snapshot" --device cuda:0 --seed 13 \
    --cache results/joint-cache.pt --out results/joint

cmp results/selector/selector.json pusher_model/weights/pusher-selector.json
cmp results/joint/final.pt pusher_model/weights/pusher-tace-joint.pt
```

[Selector fitting](../pusher_selector/train.py) requires the original local release with its attempts, probes, parent ledger and linked evidence. The default primary-only fit uses 1,207 training parents from 1,205 formulas including unsuccessful searches. It scores attempted direct outcomes as 1 for strict, 0.5 for tolerance-only and 0 for unsuccessful. Untried actions have no outcome label. Adaptive extensions are excluded. The four linear heads cover cells, mode sets, projected displacement power and duplicate likelihood. The L2 penalty is 0.03 and the comparison weight is 1. The command writes five formula folds, development statistics and the full selector. Use `--all-stages` only as a separate fit.

[Joint training](../train_joint.py) keeps TACE frozen. [View construction](../pusher_model/joint_data.py) adds 399 competing-mode views for 942 total. Average the squared velocity error over views per daughter, then daughters per parent. The default fit uses 50 epochs, batches of 128, AdamW with weight decay 0.01, gradient norm clipping at 1 and a cosine schedule from 0.001 toward 0.00005. For internal development, `--holdout 0` through `--holdout 4` reserve one SHA-256 formula fold inside training. The released checkpoint uses all training formulas. Reuse a tensor cache only with matching data, settings, mode policy and encoder device type.

The two `cmp` checks passed in the reference environment. Torch serialization and numerical kernels can differ across versions and devices. Compare [the regression results](validation.md) as well as hashes. To evaluate your own weights, supply `--selector results/selector/selector.json --checkpoint results/joint/final.pt` to validation. For generation, add `--generator flow --cell fixed`. [SHA256SUMS](../models/SHA256SUMS) identifies every released file. The baseline digests begin with `78d3d18a3f3e` for Portfolio, `c98bcb37a7d3` for the joint flow and `448ff14c92d0` for TACE-OAM-L.

## Evaluate on validation data

```bash
pusher score --snapshot "$snapshot" --checkpoints results/joint/final.pt --out results/archive-score
pusher score --snapshot "$snapshot" --scheduled --out results/scheduled-score
pusher validate --snapshot "$snapshot" --ids mp-1256 --out results/physical --device cuda:0
pusher validate --snapshot "$snapshot" --proposals-only --out results/starts --device cuda:0
```

- [Score](../evaluate_joint.py) is a CPU coefficient diagnostic with 512 draws and seed 177. The default uses archived training-style views. The scheduled variant projects every validation target onto a parent-only deterministic selection, retaining zero overlaps. It requires the original local ledger. Compare full-fit joint checkpoints of the same type and data identity. Neither score tests phonons.
- [Validate](../pusher/validation.py) uses the local ledger, matched snapshot and validation-only parents. The default cohort has at least two labels per parent. Use `--cohort labeled` for all 34. Restrict with `--ids` or omit `--proposals-only` to measure every selected parent. The study seed defaults to 29. Each parent seed is the integer from the first 15 hexadecimal digits of SHA-256 of the compact JSON array `[29,"mp-1256","validation-generation"]` with the chosen seed and ID. Matching to archived daughter geometries happens after generation. The output adds `validation.json` with per-parent counts and strict archive matches.

## Recursive data and future conditioning

```bash
bundle=../02_dataset_creation/recursive/bundles/pusher-recursive-277fa0fa2a46135c.zip
pusher train --snapshot "$bundle" --out results/recursive --cache results/recursive-cache.pt --device cuda:0
pusher score --snapshot "$bundle" --checkpoints results/recursive/final.pt --out results/recursive-score
```

A merged release directory or portable ZIP with training and validation rows works directly for joint or folded training. Local paths resolve relative to the collection containing `releases/` or `recursive_releases/`. The ZIP uses `features.json`, `index/manifest.json`, `index/pairs.jsonl` and the referenced parent, spectrum and verification files. A training-only slice lacks the required validation split. Keep each parent, reduced formula and recursive root in one split. Group descendants by `root_id` with `parent_id` as fallback. The reader preserves native and folded-Γ site maps. Train against the mapped daughter, leaving the original measured relaxation, wrapping and lineage in the dataset.

The [checked bundle](evidence/recursive.json) has 706 training pairs and 53 validation pairs. Its 7,769 signed training paths leave 187 pairs without a signed scan. Recursive paths alone supply no force-probe labels. Use the dataset worker's `recursive/run probe-view` for [scan-backed conditioning](../pusher_model/probe_data.py). Keep new features versioned with their settings, masks and checkpoint format. Keep missing measurements explicit and exclude descendant outcomes from inference features. Extra 64³ and off-grid audits can select training rows independently of the frozen v1 inference criterion.

The dataset worker can still copy [sample_tace.py](../sample_tace.py) with `pusher_model/` for its isolated compact sampler. [train_tace.py](../train_tace.py) supplies shared serialization for its pinned joint trainer. These compatibility entry points preserve the worker's original streams. For new work use `pusher`.
