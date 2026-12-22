# Pusher v1.4

Pusher searches for lower-energy daughter crystals starting from an unstable periodic parent. It proposes soft-mode displacements, relaxes the atomic positions and lattice at zero pressure with TACE-OAM-L, and tests harmonic stability on finite grids.

**v1.4 keeps the v1.3 LowK algorithm, frozen weights and stability thresholds.** It reuses the 16³ subset of the 32³ mesh and stops a daughter check after 3³ only when qualification is already impossible. Every potential pass still needs both force lattices. The default generation limit now depends on available memory. Use `--max-sites 48` for a matched v1.3 search.

## Quick start

Use Linux x86-64, Python 3.12 and an NVIDIA GPU with a CUDA 12.8 compatible driver. From the v1.4 source directory, install Pusher and its scientific dependencies in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
pusher doctor
pusher generate examples/ZrIr.cif
```

For your own material, run either command from the directory containing the structure.

```bash
pusher generate parent.cif
pusher generate POSCAR
```

Supply **one fully occupied, ordered, unconstrained periodic structure** with a right-handed cell. The first calculation downloads the [318 MiB TACE weights](THIRD_PARTY_NOTICES.md) and verifies their SHA-256 digest. Pusher prints the output directory, normally `results/parent/` or `results/POSCAR/`. Repeated invocations choose a new numbered directory. Use `--out DIR` for an explicit location.

The default search uses four LowK draws, seed 29, two Torch CPU threads and automatic GPU selection. Increase `--samples` for more attempts. On CUDA, `--max-sites auto` estimates a cap from the parent, 85% of available VRAM and 80% of available RAM. A larger cap may increase runtime and change the sampled cells. See [budget controls](docs/cli.md#supercell-budget) and [measured memory use](docs/supercell/memory.md).

## Read a result

The final table has a parent row and one row per proposal. In the [archived two-cell ZrIr example](docs/cli.md#zirconium-iridium-example), two draws converged to the same structure. Only their representative underwent phonon verification.

| Structure | Space group | Atoms | ΔE (meV/atom) | Min ν (THz) | Stability |
| --- | --- | ---: | ---: | ---: | --- |
| parent | P4/mmm (123) | 2 | 0.0000 | −2.2328 | Unstable |
| draw-001 | Cmmm (65) | 4 | −51.0740 | — | Duplicate 002 |
| draw-002 | Cmmm (65) | 4 | −51.0740 | +0.1038 | Stable |
| draw-003 | Pmmm (47) | 12 | −39.1445 | −0.7226 | Unstable |
| draw-004 | Cmmm (65) | 16 | −42.1724 | −0.4748 | Cell conflict |

**Stable** means a distinct lower-energy representative passed the force, stress and harmonic agreement checks with all four retained minima ≥ 0 THz. A small negative minimum can pass the tolerance checks and still receive zero strict credit. A parent may yield no strict daughters. Treat the results as MLIP candidates for further study.

New evaluations show **3³ veto** when the smaller force cell alone rules out qualification. For example, the archived draw 003 already failed at −0.5408 THz on the 3³ cell. With those same measurements Pusher would skip its 4³ calculation. Draw 004 would still require both cells to reveal the conflict. See the [equivalence checks and measured timings](docs/adaptive-verification.md).

| Look in | Contents |
| --- | --- |
| `stable/` | Strict daughters as CIF, POSCAR and full-precision JSON, numbered by draw |
| `summary.csv` | Parent and all attempts, space groups, atom counts, energy changes, measured minima, decisions and paths. Unmeasured minima are blank. |
| `phonons/` | Parent and representative phonon plots, including measured instabilities |
| `tolerance_only/` | Qualified structures with a negative minimum, kept separate |
| `input/`, `parent/`, `proposals/` | Original CIF or POSCAR, parent screening and unverified starting structures |
| `report.json`, `evaluation/` | Decisions, groups, trajectories, primitive-cell checks and signed-force archives |
| `plan.json`, `resources.json`, `draws.json`, `receipt.json`, `manifest.json` | Settings, memory snapshot for admitted parents, effective site budget, proposals and checksums |

## Common commands

```bash
pusher generate examples/POSCAR --gpu 0 --max-sites 48 --out results/hoga2 --parent-id mp-1256
pusher summary results/hoga2
pusher summary results/hoga2 --json
pusher resume results/hoga2
pusher verify results/hoga2 --extra-q

pusher batch examples/POSCAR examples/ZrIr.cif --out results/set
pusher batch crystals/ --gpu 0 --out results/screen --non-interactive --offline
```

`summary` reads saved results. `resume` completes pending work and repairs exported files. It can rebuild a report on CPU when all physical evidence is present. `verify` replays the stored evidence on CPU and checks the files listed in the export manifest. The optional extra probes preserve the primary classification and write `extra-q.json`. Transfer the **whole directory** to retain replay and resume capabilities.

See the [CLI guide](docs/cli.md) for cache setup, Slurm, batch recovery, exit codes and interpretation. Run `pusher generate --help` to see all sampling controls.

### CPU sampling and GPU evaluation

```bash
pusher sample examples/mp-1256 --device cpu --out results/split
pusher evaluate results/split --gpu 0
pusher verify results/split
```

LowK can sample a previously screened directory without TACE weights. Screening a raw structure and evaluating daughters require CUDA. CPU and GPU source noise differ for the same seed.

### Python

```python
from pathlib import Path
from pusher import Config, generate
from pusher.results import publish

run = Path("results/python")
report = generate("examples/POSCAR", run, config=Config(parent_id="mp-1256", max_sites=48))
publish(run, report)  # Add the CLI summaries, POSCARs and plots.
for daughter in report["daughters"]:
    print(run / daughter["cif"], daughter["delta_mev_atom"], daughter["minima_thz"])
```

## The search

1. Relax the parent at fixed lattice. Require an instability below −0.10 THz in both 32³ screenings. The [frozen v1.0 Portfolio](pusher_model/weights/pusher-selector.json) selects the generation cell and number *k* of unstable eigenspaces.
2. Use the *k* lowest signed frequencies compatible with that cell. Keep degenerate branches and conjugate pairs together. Apply a random displacement with 0.10 Å projected RMS.
3. Relax the atoms and all strains at zero pressure. Reject unconverged endpoints, parent returns and structures without an energy decrease.
4. Test smaller translation periods with spglib and recheck energy, forces and stress with TACE. Retain the original endpoint if equivalence fails.
5. Group equivalent minima across supercells. Test a low-cost representative of each group on the 3³ force lattice first. Every potential pass, including tolerance-only, must complete both the 3³ and 4³ force lattices on the 16³ and 32³ meshes.

The [numerical recipe](docs/lowk.md) documents primitive-cell verification, cross-supercell matching and replay of older runs. The [paired benchmark](docs/cell-benchmark.md) measures the cost and recall tradeoff. Matching can miss a strict structure when nearly identical members differ in finite-size convergence.

## v1.4 compared with v1.3

Both versions found one strict representative for ZrIr and three for HoGa₂. The two parent decisions and all seven group classifications agreed. No group was tolerance-only. The [paired runs](docs/release-1.4.md) used the same raw inputs, four attempts, 48-site cap, seeds, GPU and software environment.

| Version | Daughter 4³ checks | Distinct strict minima | Total wall time | Wall time per strict minimum |
| --- | ---: | ---: | ---: | ---: |
| v1.3 | 7 | 4 | 218.54 s | 54.64 s |
| v1.4 | 5 | 4 | 205.30 s | 51.32 s |

The measured reduction was **6.06%**. These are two examples with one run per version. Savings depend on how often 3³ rules out a daughter and how much time goes to force evaluations. On identical saved parent screens, v1.4 reproduced all eight proposals exactly. Fresh GPU screening changed one generation cell. All four strict structures matched across versions.

## Historical v1.2 benchmark

The [archived matched study](docs/variable-cell/benchmark.md) closed early. It covers the first **115 of 211 eligible held-out parents**, with four attempts each at study seed 29. Every arm used the same simultaneous variable-cell relaxation and strict primary checks. The V1 row uses the v1.0 proposal models with that relaxation. Each rate counts distinct strict minima per million evaluated atoms, including references, relaxation, rebuilds and phonons.

| Proposal method | Strict minima | Parents with ≥1 | Parents with ≥2 | Evaluated atoms | Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| **LowK, original v1.2** | **108** | **58** | **27** | **94,377,642** | **1.144** |
| V1, original Portfolio and Joint Flow | 105 | 55 | 30 | 96,607,636 | 1.087 |
| VC, both variable-cell refits | 77 | 51 | 21 | 66,248,754 | 1.162 |
| Low1, single lowest feasible mode | 38 | 35 | 2 | 39,129,829 | 0.971 |

LowK had 113 qualified groups, including five tolerance-only groups. Its strict rate had a parent-bootstrap 95% interval of 0.895–1.430. The prespecified VC/LowK rate ratio was 1.016 with an adjusted interval of 0.789–1.300. These single-seed, partial results do not establish superiority. The cost metric excludes shared parent screening, proposals and CPU checks. Recompute the [published statistics](docs/variable-cell/summary.json) with `python docs/variable-cell/reanalyze.py` using only the anonymous paired counts.

## Limitations

- Strict means qualified under TACE-OAM-L and nonnegative **on the sampled 16³ and 32³ grids in both 3³ and 4³ force cells**. Small negatives near Γ can escape even a 64³ mesh. In the first 110 parents with additional checks, only **51 of 102** primary strict LowK minima remained nonnegative on all extra probes.
- Finite harmonic tests cannot establish stability throughout the Brillouin zone, DFT agreement or finite-temperature stability. The calculation omits non-analytical polar corrections.
- The catalog and site limit restrict accessible periodicities. The largest force calculation contains 64 times the generation site count. Auto uses a [memory estimate](docs/supercell/memory.md) and can select different limits on a busy GPU. The historical 48-site option uses at most 3,072 sites for a daughter force calculation. Memory use, runtime and floating-point differences depend on hardware and batching. Near a cutoff, a new run can change the selected representative or decision.

## Reproduction and earlier versions

```bash
python -m unittest tests.test_lowk -v
python -m unittest tests.test_mesh tests.test_adaptive tests.test_budget -v
python -m unittest discover -s tests -v
```

The [LowK checks](docs/lowk.md) use validation examples only. Preserve held-out labels and assessment outputs separately from training and selection. No model was retrained for v1.4.

| Earlier inference | Flags in v1.4 | Frozen source |
| --- | --- | --- |
| Fixed cell with original weights | `--generator flow --cell fixed --max-sites 48` | [v1.0](https://github.com/brobingo10/pusher-v1/tree/1644c005bb00a59c08bea3c72e21b19f5a42a2da) |
| Variable cell with refitted weights | `--generator flow --cell variable --max-sites 48` | [v1.1](https://github.com/brobingo10/pusher-v1/tree/v1.1) |
| LowK with the original generation budget | `--max-sites 48` | [v1.3](https://github.com/brobingo10/pusher-v1/tree/5695ca2a43abe1efcdbe3608b49e1c405ee0c43a) |

See the [fixed-cell architecture](docs/architecture.md), [original training guide](docs/training.md), [v1.1 model card](docs/variable-cell.md), [original regressions](docs/validation.md) and [ablations](experiments/README.md). The `validate` command remains the v1.0 fixed-cell study. Use `generate` for LowK and `verify` for evidence replay.
