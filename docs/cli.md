# Pusher v1.4 command guide

## Install and check the environment

Use the [quick start](../README.md#quick-start) from a v1.4 checkout or extracted source archive. For development, `python -m pip install -e .` makes edits visible to the installed command. The wheel also installs with `python -m pip install dist/pusher_crystals-1.4.0-py3-none-any.whl`. Example inputs are in the source tree.

For a pinned reproduction environment on Linux x86-64 with Python 3.12, use a new virtual environment and the supplied lock.

```bash
python -m pip install --no-deps -r requirements.lock
python -m pip install --no-deps .
python -m pip check
pusher --version
pusher doctor
```

Installation needs registry and GitHub access, or packages staged by your site. The pinned Torch build includes CUDA libraries. Raw screening and physical evaluation require an NVIDIA GPU. `pusher doctor` checks imports, dependency versions, OpenEquivariance, GPU allocation and weight identities. It reports an uncached model as a first-use download. Use `pusher doctor --device cpu` on a login node to skip GPU checks.

### Model cache

Pusher ships the frozen Portfolio selector and legacy flow weights. The external [TACE-OAM-L model and license](../THIRD_PARTY_NOTICES.md) come from a pinned Hugging Face revision. Pusher checks SHA-256 before loading. Downloads use a lock and an atomic rename. An explicit path must already exist. A digest mismatch stops the calculation and leaves the file intact.

The lookup order is `--tace FILE`, `TACE_CHECKPOINT`, then the cache. Set `PUSHER_CACHE_DIR` to choose the cache directory. Without that override, an existing `models/TACE-OAM-L.pt` in the working directory takes precedence over `$XDG_CACHE_HOME/pusher/` or `~/.cache/pusher/`. Legacy `models/fetch.sh` still populates the checkout.

```bash
# Connected login node, in a directory shared with the compute nodes
export PUSHER_CACHE_DIR="$HOME/.cache/pusher"
pusher doctor --device cpu --download

# Compute node with the same cache
export PUSHER_OFFLINE=1
pusher doctor --gpu 0 --offline
```

`--offline` or `PUSHER_OFFLINE=1` disables automatic model downloads. To use a read-only site installation, point `TACE_CHECKPOINT` to its verified file. LowK sampling from a screened directory, reading a summary and CPU verification need no external weights.

## Generate and inspect

```bash
pusher generate parent.cif
pusher generate POSCAR --samples 8 --max-sites 48 --gpu 0 --out results/trial
pusher summary results/trial
pusher summary results/trial --json > trial.json
pusher verify results/trial --extra-q
```

Use `--device auto` (default), `--device cuda` or a visible GPU number with `--gpu N` or `--device cuda:N`. Pusher respects `CUDA_VISIBLE_DEVICES`. If a scheduler exposes only physical GPU 3, its visible index is 0. `--threads` sets Torch CPU threads, default 2.

The default seed is 29 for LowK. Passing `--parent-id mp-1256` derives a different, reproducible seed from the study seed and that ID. Use it to compare with the [historical HoGa₂ example](lowk/example/report.json). Without an ID, the same seed is used directly for each parent, including in batch mode. Run an ensemble together because the selection history and random streams are shared within it.

### Supercell budget

On CUDA, `generate`, `sample` and `batch` use `--max-sites auto` to size each search from the parent and current memory availability. The default `--vram-fraction 0.85` allows estimated peak CUDA reservation up to 85% of reusable VRAM on the selected device. Choose a value above zero and at most one. The planner also keeps 20% of available host RAM in reserve and honors Linux cgroup limits. See [estimates, overhead and limitations](supercell/memory.md).

```bash
pusher generate POSCAR --vram-fraction 0.75 --out results/shared
pusher generate POSCAR --max-sites 48 --out results/legacy
pusher batch inputs/ --parent-copies 4 --max-force-sites 8192 --out results/bounded
```

- **Fixed searches.** `--max-sites N` preserves the requested search cap independently of free memory. Use `--max-sites 48` with the default selector settings to reproduce v1.3. Raw screening and physical evaluation still check the available memory. If a selected system is unsafe, Pusher stops before the calculation without changing the proposals.
- **Optional limits.** `--parent-copies K` adds a ceiling of `max(48, K × parent_sites)` to auto. `--max-force-sites F` caps all force cells, including raw screening, and bounds generation by `floor(F / 64)` even for an explicit site request. Neither limit is required. The last example restores the earlier four-copy and 128-site bounds where memory permits.
- **CPU proposals.** Without an assigned evaluation GPU, auto uses the four-copy target with a 48-site floor and a host memory check. The evaluation GPU is checked when the saved sample is evaluated. Training and fixed-cell validation retain their 48-site defaults.

A parent with **n** sites generates `n × det(H)` sites for an integer commensurate matrix H. For example, doubling a 54-site parent requires 108 generation sites and a 6,912-site force cell. Only compatible unstable modes within the resolved budget can be drawn. A zero-proposal report explains an exclusion.

`plan.json` records the controls and `resources.json` freezes the planning snapshot before sampling. New automatic plans record `budget_policy=whole_parent_v1`. This policy checks the 3³ and 4³ force lattices at whole multiples of the parent. Earlier automatic plans retain the original continuous size bound. Fixed searches keep their numeric cap.

For a qualified parent, `draws.json`, `report.json` and JSON summaries include the resolved `supercell_budget`, the limiting resource and estimated peaks for the largest allowed multiple of the parent. The batch CSV includes each parent’s effective cap. Resume reuses the recorded search budget and checks current resources before physical work. Start a fresh output directory to change the search.

### Zirconium iridium example

The archived v1.3 run of `pusher generate examples/ZrIr.cif --max-sites 48` gave one strict daughter in four attempts on a GeForce RTX 5090. See the [CSV](cli-example/summary.csv), [plan](cli-example/plan.json), [report](cli-example/report.json), [extra probes](cli-example/extra-q.json), [CIF](cli-example/stable/daughter-002.cif) and [POSCAR](cli-example/stable/daughter-002.POSCAR). These selected files illustrate one run. Retain the complete directory to replay your own calculation.

![Signed phonon dispersion of the ZrIr representative along the ASE Bravais path](cli-example/phonons/draw-002.png)

- The space group uses spglib at 0.01 Å symmetry tolerance. A smaller accepted primitive cell determines the atom count, symmetry and exported geometry. The original count remains in `original_atoms`. For example, the 32-site first draw reduced to four sites and matched draw 002.
- ΔE is the energy per atom of the selected endpoint minus the energy per atom of the undisplaced expanded parent, in meV. The parent row is the zero reference. POSCAR sites are grouped by element. Use the JSON record for the exact evaluation order.
- The reported minimum is the lowest measured signed frequency after excluding the three rigid translations at Γ. Plots use the largest measured force lattice along a Bravais path in the verified cell. If the lattice type cannot be identified, the plot uses a path with explicit fractional coordinates. A path may miss the grid minimum. Imported screens have a weighted 8³ conditioning histogram in place of the parent dispersion.
- The example above predates [adaptive daughter verification](adaptive-verification.md). A **3³ veto** (`fc3_veto` in the CSV) means that the 3³ evidence alone rules out qualification. The reason column identifies the failed test. The 4³ columns stay blank, and the plot uses the 3³ lattice when frequencies are available. An ambiguous Γ translation test has a diagnostic instead of minima or a plot.
- A dash means there is no independent measurement. Duplicate rows refer to the measured representative. A cell conflict means the two force lattices disagree about the instability threshold. A nonnegative frequency alone cannot override failed convergence or force checks.
- `stable/` contains strict representatives. `tolerance_only/` holds qualified structures with a negative minimum. `extra-q.json` reports sensitivity to 64³ and off-grid probes. A strict primary result may fail those additional probes. None of these harmonic checks establish DFT or finite-temperature stability.

Table and file numbering starts at one. For example, `draw-002`, `stable/daughter-002.cif` and `phonons/draw-002.png` correspond to `evaluation/1/` and JSON index 1. The [reduction and grouping checks](lowk.md#primitive-cell-verification) retain full-size force lattices and the unreduced trajectory for replay.

## Resume and verify

```bash
pusher resume results/trial
pusher sample examples/mp-1256 --device cpu --out results/split
pusher resume results/split --gpu 0
pusher verify results/split
```

- `summary` inspects the saved state without writing. `--json` returns the counts and rows at full precision for a completed run.
- `resume` uses the original seed, selector and inputs. If a single screened import stopped before copying the full parent, repeat the original command with the same `--out`. A batch can recover that import from the source path in `batch.json`.
- LowK checkpoints active relaxation paths every 50 steps and saves individual displacement forces until the force archive is complete. Pending calculator work requires the original evaluation runtime. Repeat explicit model paths if needed. A GPU or backend failure during primitive evaluation now interrupts the run before recording a reduction. Older `invalid_observation` records may also represent a backend failure. Review the original logs before relying on those records.
- A completed `sample` can start evaluation on a different device with `resume` or `evaluate`. When the physical evidence is complete, `resume` can rebuild the summary and report on CPU without loading TACE. It can also regenerate CSV, CIF, POSCAR and plots. `--no-plots` skips rendering and retains links only to plots matching their prior checksums.
- `verify` replays daughter trajectories, grouping and signed-force phonons on CPU. For raw inputs it also checks the parent's starting coordinates, fixed-cell trajectory and phonon replay. Imported screens contain the parent conditioning data and spectrum only. Keep `parent/`, `evaluation/`, the proposal files, JSON receipts and daughter records together.
- When `manifest.json` is present, `verify` checks its file digests after physical replay. Changed or missing exports cause a nonzero exit even if physical replay passed. Use `resume` to repair them. Recover altered calculation evidence from a trusted copy. Python API runs without a manifest support physical replay alone.
- New evaluations record `daughter_verification` in `evaluation/inputs.json`. Evaluations started before this field was introduced retain the original two-cell schedule on resume and verification.

## Batches and Slurm

```bash
pusher batch examples/POSCAR examples/ZrIr.cif --out results/set
pusher summary results/set
pusher resume results/set --offline
```

Batch accepts explicit files, screened parents or input directories. A directory scan is nonrecursive and sorted, accepting CIF, VASP, POSCAR and CONTCAR files. Parents run serially on one GPU and reuse the calculator. Numbered subdirectories avoid collisions. The root `summary.csv` and `batch-results.json` record parent counts and errors after each parent. Per-parent directories contain the full structure tables. Failed parents do not stop later ones. Resume skips intact completed jobs, repairs damaged exports and continues unfinished calculations. Keep unstarted inputs at their original paths.

For a Slurm job, first stage the cache on a connected node. Adjust the GPU request and environment paths to your cluster.

```bash
#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --output=pusher-%j.log
set -eu
source .venv/bin/activate
export PUSHER_CACHE_DIR="$HOME/.cache/pusher"
export PUSHER_OFFLINE=1
pusher doctor --gpu 0 --non-interactive
pusher batch crystals/ --gpu 0 --threads "$SLURM_CPUS_PER_TASK" \
  --out "results/job-$SLURM_JOB_ID" --non-interactive
```

No command prompts for input. Interactive terminals show live counts and elapsed time. Redirected output, `NO_COLOR`, `--plain` and `--non-interactive` disable animation and ANSI styling. `--no-progress` hides live bars. `--quiet` keeps final output and errors. Stage logs go to stderr. Use `--json` for machine-readable stdout. Exit 0 includes a completed search with zero strict daughters, 1 signals a runtime error or partial batch failure, 2 signals invalid command syntax and 130 indicates a keyboard interrupt.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| CUDA unavailable | Run `pusher doctor` inside the GPU allocation. Use visible device indices. CPU-only nodes can sample a screened parent or verify an archive. |
| Missing or corrupt model | Check `--tace` and `TACE_CHECKPOINT`. Move a corrupt cache file aside and run `pusher doctor --download` on a connected node. |
| Out of memory | Resume on a free GPU with the same runtime, or use a new directory with a smaller `--max-sites`. Reduction happens after relaxation and preserves the original force lattice. |
| No proposals | Read the reason in the table or `report.json`. A stationary saddle must pass both force-cell screens and admit a compatible period within the site limit. |
| Changed inputs or receipt mismatch | Restore the original files or start a new run. Never edit a run plan to bypass the checks. |
| Unexpected exception | Repeat with `--debug` for a traceback. Include `pusher doctor --json` and the run plan in a bug report after reviewing local paths. |
