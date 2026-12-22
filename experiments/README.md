# Reproducing ablations

Keep the same parent, seed, number of attempts, site budget and device. Use a new run directory for each arm. Replace `sample` with `generate` and use CUDA to compare relaxed and verified outputs. Each strategy changes the distribution of starts, so report draws and distinct outcomes separately.

```bash
for strategy in portfolio deterministic learned unlearned compact independent primary8; do
    pusher sample examples/mp-1256 --generator flow --cell fixed --max-sites 48 --device cpu --threads 1 --strategy "$strategy" \
        --seed 938678763914205859 --out "results/ablation-$strategy"
done
python -m pusher_selector.sample --parent examples/mp-1256 --select-only joint \
    --out results/selection-only
```

## Selection strategies

[The schedule](../pusher_selector/schedule.py) accepts the following choices. Selection-only mode exports probabilities and exact supercell mappings without loading TACE weights.

| Strategy | Change |
| --- | --- |
| `portfolio` | Default anchor where feasible for multiple draws, then learned sampling with history |
| `learned` | Learned choices from draw one |
| `deterministic`, `softest` | Reuse the deep compatible set or its first eigenspace |
| `compact` | Historical diverse compact schedule used by the recursive sampler |
| `unlearned` | Structural and cost rules without fitted logits |
| `independent` | Disable the history penalty and sample without the default anchor |
| `primary8` | Keep the primary 8³ catalog |
| `cells`, `modes` | Vary cells with deepest spanning sets, or vary sets within the default cell |
| `complete` | Enumerate the extended within-cell set choices |

For the joint and folded flows, compare `--generator flow` with `--generator source` and `--generator fixed`. The latter uses the original projected direction at 0.10 Å RMS with matched transverse damping. These controls reuse the flow's random stream and may still compute its predictions.

## Checkpoints and trainers

All files are listed in [SHA256SUMS](../models/SHA256SUMS). Select the original models with `--generator flow --cell fixed --max-sites 48` and choose a file with `--checkpoint`. Joint and folded models default to Portfolio. The other flows default to deterministic selection. Specify the strategy explicitly in matched experiments.

| Location | Contents |
| --- | --- |
| `pusher_model/weights/pusher-tace-joint.pt` | Released joint flow with the fitted `pusher-selector.json` |
| `pusher_model/weights/pusher-tace-folded.pt` | All compatible unstable modes in the selected cell, 58,396 trainable parameters, 982 training views |
| `pusher_model/weights/pusher-tace-radial.pt` | Radial flow trained on signed scans |
| `pusher_model/weights/pusher-tace-force-{measured,masked}.pt` | Force-conditioned flow and its masked control |
| `pusher_model/weights/flow.pt` | Historical species-embedding generator. New physical measurements still use TACE-OAM-L |
| `experiments/checkpoints/cartesian*.pt` | TACE and original species controls, default, lower learning rate and relative loss |
| `experiments/checkpoints/recursive/*.pt` | Folded recursive experiments gamma01, paths01, filtered01 and round01 through round07 |

The extra experimental checkpoints live in the Git checkout. The wheel includes the weights in `pusher_model/weights/`. Run the following from the repository root with the full source release.

```bash
snapshot=../02_dataset_creation/releases/6345bb63e6f7f31c
pusher train --folded --encoder-device cpu --device cuda:0 --snapshot "$snapshot" \
    --cache results/folded-cache.pt --out results/folded
python -m experiments.train_cartesian --snapshot "$snapshot" --device cuda:0 --out results/cartesian
python -m experiments.train_soft_modes --snapshot "$snapshot" --device cuda:0 --out results/radial
python -m experiments.train_soft_modes --snapshot "$snapshot" --device cuda:0 \
    --force-probes measured --out results/measured
```

The folded trainer uses four CPU threads for descriptor extraction. Cartesian variants take `--species-control`, `--lr 0.0001` or `--relative`. Use `--force-probes masked` for the paired force control. [Measured conditioning](../pusher_model/anharmonic.py) uses a zero reference and two additional signed force probes at 0.075 Å RMS capped at 0.15 Å peak. It forms even and odd residuals after subtracting the harmonic response. These experiments require [scan-backed records](../docs/training.md#recursive-data-and-future-conditioning). The production joint flow remains frozen with respect to these inputs.
