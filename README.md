# Pusher v1.2

**LowK is the default for `pusher generate`, `pusher sample` and the Python API.** It searches an ordered parent crystal for distinct, lower-energy daughters at zero external pressure. The only learned component for proposing displacements is the [frozen v1.0 Learned Portfolio](pusher_model/weights/pusher-selector.json). TACE-OAM-L supplies the energies, forces and stresses for the physical calculations.

1. Screen the parent at fixed lattice. Portfolio chooses each generation supercell and the number *k* of unstable eigenspaces.
2. Take the *k* lowest signed frequencies compatible with that exact cell. Keep degenerate branches and conjugate pairs together. Draw a random displacement with **0.10 Å projected RMS**.
3. Relax the atomic positions and all lattice strains together at zero pressure. Reject unconverged endpoints, parent returns and structures without an energy decrease.
4. Group equivalent structures, verify phonons once per representative and return only strict finite-grid results as daughters.

LowK runs without Joint Flow, its encoder or any variable-cell-trained weights. Earlier models remain available by explicit request. See the [numerical recipe and regression evidence](docs/lowk.md).

## Install

The reference environment is Linux x86-64, Python 3.12 and PyTorch 2.10.0+cu128. Raw crystal screening and physical evaluation require an NVIDIA GPU with a CUDA 12.8 compatible driver and a C++ build environment for OpenEquivariance. The lock includes CUDA packages even for CPU sampling.

```bash
git clone --branch v1.2 https://github.com/brobingo10/pusher-v1.git
cd pusher-v1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps -r requirements.lock
python -m pip install --no-deps -e .
python -m pip check
pusher --version
bash models/fetch.sh
```

The fetch script downloads the external 318 MiB TACE-OAM-L file and checks the [weight digests](models/SHA256SUMS). Set `TACE_CHECKPOINT` to its absolute path when working outside the checkout. You can skip the download for sampling from a previously screened parent and for CPU replay. See [source credits](THIRD_PARTY_NOTICES.md).

## Generate daughters

Supply one fully occupied, unconstrained periodic CIF or POSCAR with a right-handed cell. To run the included HoGa₂ example with Worker 10's per-parent seed convention, use

```bash
pusher generate examples/POSCAR --out results/hoga2 --device cuda:0 \
    --samples 4 --seed 29 --parent-id mp-1256
pusher verify results/hoga2
pusher verify results/hoga2 --extra-q
```

In the [example run](docs/lowk/example/report.json), three of four attempts produced distinct strict daughters on the primary grids. All three remained nonnegative on the [additional probes](docs/lowk/example/extra-q.json). Download the [first](docs/lowk/example/stable/daughter-001.cif), [third](docs/lowk/example/stable/daughter-003.cif) and [fourth](docs/lowk/example/stable/daughter-004.cif) structures. A parent can yield zero or more strict results.

For your own crystal, `pusher generate parent.cif --out results/my-crystal` uses four attempts, a 48-site cap, temperature and diversity 1, two CPU threads and automatic device selection. Without `--parent-id`, `--seed` is the direct random seed, default 29. With the ID, Pusher derives a per-parent seed and saves both values. Run the entire ensemble together to preserve Portfolio history and random streams. Use a fresh output directory when changing settings.

### Read the results

| File | Meaning |
| --- | --- |
| `report.json` | `daughters` lists strict representatives. `tolerance_only` lists other qualified representatives. `counts.qualified` includes both. Inspect attempts, groups, minima and rejection reasons here. |
| `stable/` | Strict CIFs and full-precision relaxed JSON records. All four retained minima are nonnegative on the primary finite grids. |
| `tolerance_only/` | Separate diagnostic exports with at least one small negative minimum. They earn zero strict credit. |
| `extra-q.json` | Optional 64³ and off-grid checks. Inspect `nonnegative` per group before using a shortlist. The primary decision stays unchanged. |
| `plan.json`, `receipt.json`, `parent/`, `evaluation/` | Input identities, screening evidence, trajectories and signed forces needed for independent replay. |
| `draws.json`, `proposals/` | Unverified starts. JSON indices begin at zero and CIF names begin at one. Evaluation reads the unrounded JSON. |

### Split sampling and evaluation

```bash
pusher sample examples/mp-1256 --out results/split --device cpu --parent-id mp-1256
pusher evaluate results/split --device cuda:0
pusher verify results/split
```

Transfer the whole run directory between machines. CPU and CUDA source noise differs for the same seed. Worker 10 used CUDA for the source and CPU for the projection.

### Python

```python
from pathlib import Path
from pusher import Config, generate

run = Path("results/python")
report = generate("examples/POSCAR", run, config=Config(parent_id="mp-1256"))
for daughter in report["daughters"]:
    print(run / daughter["cif"], daughter["delta_mev_atom"], daughter["minima_thz"])
```

## Worker 10 benchmark

The [archived matched study](docs/variable-cell/benchmark.md) closed early. It covers the first **115 of 211 eligible held-out parents**, with four attempts each at study seed 29. Every arm used the same simultaneous variable-cell relaxation and strict primary checks. The V1 row uses the v1.0 proposal models with that relaxation. Each rate counts distinct strict minima per million evaluated atoms, including references, relaxation, rebuilds and phonons.

| Proposal method | Strict minima | Parents with ≥1 | Parents with ≥2 | Evaluated atoms | Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| **LowK, v1.2 default** | **108** | **58** | **27** | **94,377,642** | **1.144** |
| V1, original Portfolio and Joint Flow | 105 | 55 | 30 | 96,607,636 | 1.087 |
| VC, both variable-cell refits | 77 | 51 | 21 | 66,248,754 | 1.162 |
| Low1, single lowest feasible mode | 38 | 35 | 2 | 39,129,829 | 0.971 |

LowK had 113 qualified groups, including five tolerance-only groups. Its strict rate had a parent-bootstrap 95% interval of 0.895–1.430. The prespecified VC/LowK rate ratio was 1.016 with an adjusted interval of 0.789–1.300. These single-seed, partial results do not establish superiority. The cost metric excludes shared parent screening, proposals and CPU checks. Recompute the [published statistics](docs/variable-cell/summary.json) with `python docs/variable-cell/reanalyze.py` using only the anonymous paired counts.

## Limitations

- Strict means qualified under TACE-OAM-L and nonnegative **on the sampled 16³ and 32³ grids in both 3³ and 4³ force cells**. Small negatives near Γ can escape even a 64³ mesh. In the first 110 parents with additional checks, only **51 of 102** primary strict LowK minima remained nonnegative on all extra probes.
- Finite harmonic tests cannot establish stability throughout the Brillouin zone, DFT agreement or finite-temperature stability. The calculation omits non-analytical polar corrections.
- The catalog and site limit restrict accessible periodicities. The largest default force cell has 3,072 sites. Memory use, runtime and floating-point differences depend on hardware and batching. Near a cutoff, a new run can change the selected representative or decision.

## Reproduction and earlier versions

```bash
python -m unittest tests.test_lowk -v
python -m unittest discover -s tests -v
```

The [LowK checks](docs/lowk.md) use validation examples only. Preserve held-out labels and assessment outputs separately from training and selection. No model was retrained for v1.2.

| Earlier inference | Flags in v1.2 | Frozen source |
| --- | --- | --- |
| Fixed cell with original weights | `--generator flow --cell fixed` | [v1.0](https://github.com/brobingo10/pusher-v1/tree/1644c005bb00a59c08bea3c72e21b19f5a42a2da) |
| Variable cell with refitted weights | `--generator flow --cell variable` | [v1.1](https://github.com/brobingo10/pusher-v1/tree/v1.1) |

See the [fixed-cell architecture](docs/architecture.md), [original training guide](docs/training.md), [v1.1 model card](docs/variable-cell.md), [original regressions](docs/validation.md) and [ablations](experiments/README.md). The `validate` command remains the v1.0 fixed-cell study. Use `generate` for LowK and `verify` for evidence replay.
