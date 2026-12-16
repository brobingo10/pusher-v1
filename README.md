# Pusher v1.1

Pusher takes an ordered parent crystal and searches for distinct, lower-energy structures under fixed- or variable-cell relaxation. It screens the parent with TACE-OAM-L, chooses commensurate supercells and soft modes with Portfolio, samples a joint coefficient flow, relaxes each proposal and checks the phonons of distinct representatives.

**Use `--cell variable` to select the new Joint Coefficient Flow and Learned Portfolio together.** Both were refitted on variable-cell outcomes from release `d555a692e64e14af`. The flow used all 855 training pairs. The selector uses the recorded one-hop actions and displacement labels available on train. See the [v1.1 model card and reproduction instructions](docs/variable-cell.md).

The [partial matched benchmark](docs/variable-cell/benchmark.md) covers 115 of 211 eligible test parents. The refit used 31.4% fewer atom evaluations than v1.0 and found 26.7% fewer strict minima. The estimated 6.9% efficiency gain was statistically inconclusive.

The default retains the v1.0 fixed-cell behavior and weights. In the fixed-cell example, **four proposals for HoGa₂ produced two distinct strict daughters.** See the [first CIF](docs/example/stable/daughter-003.cif), [second CIF](docs/example/stable/daughter-004.cif) and [run report](docs/example/report.json). A parent may yield zero, one or several daughters. Stability here means a finite harmonic test on the pinned potential at the final lattice. It makes no claim of DFT, thermodynamic or finite-temperature stability.

## Install

Use Linux x86-64 and Python 3.12. Raw structure screening and daughter evaluation require an NVIDIA GPU with a CUDA 12.8 compatible driver and a C++ build environment for OpenEquivariance. The [tested environment](docs/example/plan.json) used PyTorch 2.10.0+cu128 and an RTX 5090. The lock includes CUDA packages even for CPU proposal runs.

```bash
git clone --branch v1.1 https://github.com/brobingo10/pusher-v1.git
cd pusher-v1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps -r requirements.lock
python -m pip install --no-deps -e .
python -m pip check
bash models/fetch.sh
pusher --version
```

The repository includes the fitted selector, Pusher checkpoints and small examples. The fetch script downloads the external 318 MiB TACE-OAM-L checkpoint once and checks [all weight digests](models/SHA256SUMS). To work outside the checkout, set `TACE_CHECKPOINT` to the absolute path of that file. See [attribution and upstream terms](THIRD_PARTY_NOTICES.md).

## Generate daughters

Run from the checkout. Supply a single fully occupied, unconstrained periodic CIF or POSCAR with a right-handed cell. For the v1.1 models and zero-pressure daughter relaxation, run

```bash
pusher generate examples/POSCAR --cell variable --out results/hoga2-vc --device cuda:0 --seed 29
pusher verify results/hoga2-vc
pusher verify results/hoga2-vc --extra-q
```

Parent screening remains fixed-cell. Variable-cell relaxation adjusts both the lattice and site positions of each daughter. The report records the maximum absolute principal stress and estimated standalone work in `counts.nominal_atom_evaluations`. Model hashes are in `plan.json`. The CPU replay checks every optimizer step and the phonon decisions.

The optional `--extra-q` scan tests strict daughters on a 64³ mesh and at additional wavevectors without new force calls. Read `extra-q.json` for any negative modes missed by the primary grids.

To repeat the original fixed-cell example, run

```bash
pusher generate examples/POSCAR --out results/hoga2 --device cuda:0 \
    --samples 4 --seed 938678763914205859
pusher verify results/hoga2
```

Read **`results/hoga2/report.json`** first. It gives each attempt's outcome, energy change per atom, equivalence groups and phonon minima. The requested count is a proposal budget. Generate the ensemble together so Portfolio can account for earlier selections.

| Output | Interpretation |
| --- | --- |
| `stable/daughter-*.cif` | One representative per distinct qualified group with all four retained minima ≥ 0 THz |
| `tolerance_only/daughter-*.cif` | Other qualified groups with a small negative minimum inside the protocol tolerance |
| Matching `.json` files | Full-precision relaxed geometry, energy, forces and stress |
| `draws.json`, `proposals/` | Unverified starts, including the selected parent supercells and mode choices in JSON |
| `plan.json`, `receipt.json`, `parent/`, `evaluation/` | Settings, input digests, screen, trajectories and finite-displacement evidence used for replay |

JSON draw indices are zero-based. CIF filenames count from one. An empty result has no daughter files. Check the parent decision, reason and attempt statuses. Repeating the same command reuses recorded work. Change the output directory when changing inputs, settings or sampling runtime.

### Split sampling and verification across machines

CPU sampling requires a previously screened parent, such as the included mp-1256. Copy the **whole run directory** when transferring proposals. Evaluation consumes full-precision JSON. Verification independently replays stored forces and geometry updates on CPU.

```bash
pusher sample examples/mp-1256 --cell variable --device cpu --threads 1 --out results/split
pusher evaluate results/split --device cuda:0
pusher verify results/split
```

The evaluation reads the daughter policy from the saved plan. Use a new directory to switch policies.

### Python

```python
from pathlib import Path
from pusher import Config, generate

run = Path("results/python")
report = generate("examples/POSCAR", run, config=Config(cell="variable", samples=4, seed=13))
strict_cifs = [run / d["cif"] for d in report["daughters"] if d["strict"]]
```

Both joint flows use Portfolio, four attempts, seed 13, 48 sites per generation cell, temperature and diversity 1, two CPU threads and automatic device selection. Use `pusher generate --help` for overrides, including `--checkpoint`, `--selector`, `--strategy`, `--max-sites` and `--tace`. Larger cells can exhaust GPU memory. A 48-site candidate requires up to 3,072 atoms in a force calculation.

## Train and test

The bundled seven-pair subset supports an end-to-end training and scoring check. The [v1.0 training guide](docs/training.md) covers the fixed-cell release, selector fitting, recursive bundles and physical validation.

```bash
pusher train --snapshot examples/training.zip --device cpu --epochs 2 --out results/toy
pusher score --snapshot examples/training.zip --checkpoints results/toy/final.pt --out results/toy-score
python -m unittest discover -s tests -p test_pipeline.py -v
python -m unittest tests.test_variable -v
```

- [Variable-cell models, data and training](docs/variable-cell.md)
- [Fixed-cell architecture, physical criteria and run format](docs/architecture.md)
- [Training, data contracts and checkpoint reproduction](docs/training.md)
- [Regression results, validation studies and limitations](docs/validation.md)
- [Ablations, alternative weights and conditioning experiments](experiments/README.md)
