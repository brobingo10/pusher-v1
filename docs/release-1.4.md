# Pusher v1.4 verification and performance

## What changed

The baseline is the local v1.3 release at `5695ca2a43abe1efcdbe3608b49e1c405ee0c43a`. The frozen selector, Portfolio ranking and draw history, LowK projection, pressure and relaxation settings, cell reduction, deduplication and qualification thresholds are unchanged. The physics policy remains `07cbe9be7ea87e65c4e6a17f2dc03838f4c5317dab03479cc339203c014edda6`.

| Change | Implementation | Invariant |
| --- | --- | --- |
| Reuse the 16³ subset of 32³ | [Mesh solver](../pusher/mesh.py) and [force-cell measurement](../pusher/physics.py) | Keep each grid's own order, statistics, translation mask and convergence checks, including shifted primitive meshes. |
| Defer daughter 4³ work | [Collection](../pusher/disjoint.py), [evaluation](../pusher/evaluation.py) and [independent replay](../pusher/replay.py) | Only a conclusive failure may stop at 3³. Every possible pass, including tolerance-only, requires both cells. Parent screening retains its original schedule. |
| Plan the site budget | [Planner](../pusher/budget.py), [memory estimates](../pusher/memory.py) and [graph preflight](../pusher/bounded.py) | Resolve once before sampling, store the resource snapshot and check live limits again before physical work. A memory failure cannot count as instability. |

For the historical search use `--max-sites 48` or `Config(max_sites=48)`. On CUDA, the default `auto` uses available RAM and VRAM and can change the feasible set. CPU proposals use a parent-size target subject to the host bound. See [controls and resumption](cli.md#supercell-budget). A run that started evaluation under v1.3 keeps both force cells on resume. A proposals-only run adopts the current evaluation policy when that stage starts.

## Paired raw inputs

We timed the two raw inputs included in the distribution, once per version, with cached TACE weights on a GeForce RTX 5090. Each invocation had its own process and empty run directory. The order was v1.3 then v1.4 for ZrIr, and v1.4 then v1.3 for HoGa₂. Both arms used four LowK draws, the **48-site budget**, seed 29, two Torch threads, one visible GPU, offline mode and default exports including plots. ZrIr used the direct seed. HoGa₂ used `--parent-id mp-1256`. The [machine-readable results](evidence/release-1.4.json) include matched plans, model digests, package versions, per-group decisions and clocks.

| Input | Groups | Strict | Tolerance only | Rejected | Daughter 4³ checks, v1.3 → v1.4 | v1.3 wall s | v1.4 wall s | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [ZrIr](../examples/ZrIr.cif) | 3 | 1 | 0 | 2 | 3 → 2 | 69.34 | 59.90 | −13.62% |
| [HoGa₂](../examples/POSCAR) | 4 | 3 | 0 | 1 | 4 → 3 | 149.20 | 145.40 | −2.55% |
| **Total** | **7** | **4** | **0** | **3** | **7 → 5** | **218.54** | **205.30** | **−6.06%** |

**Wall time per distinct strict minimum fell from 54.64 s to 51.32 s.** Divide total elapsed time, including parents with no successes, by the sum of strict representatives after per-parent deduplication. A zero denominator is undefined. Duplicates, rejected groups and tolerance-only groups earn no credit. The external monotonic clock runs from process launch to exit, including imports, parent screening, generation, relaxation, verification with built-in replay and export. It excludes dependency installation, queue waits, post-run checks and optional extra probes.

Both versions admitted both parents. ZrIr draws 001 and 002 were duplicates with 002 as the strict representative. Draw 003 failed on 3³ and draw 004 still needed both cells to expose a conflict. HoGa₂ draws 001, 003 and 004 qualified strictly. Draw 002 failed on 3³. The 4³ files and frequencies are absent for the two vetoes in v1.4. The lowest available frequency for a veto can differ from the original two-cell minimum.

## Numerical consistency

- **Raw runs.** Both parent decisions and all seven sets of draw indices, classifications and rejection reasons agreed. Pooling the eight strict endpoints and applying the unchanged structural matcher produced four groups, each with one endpoint from each version. JSON draw indices start at zero.
- **Saved parent screens.** The [sampling check](evidence/release-1.4-sampling.json) reproduced all eight v1.3 proposal records exactly on the same screened inputs. Independent raw runs generated different parent spectra, so none of the eight full proposal records were byte-identical. Seven retained the same generation matrix and selected IDs. Their maximum change in a projected displacement component was 8.48 × 10⁻⁶ Å or less. On ZrIr draw 001, the third selected wavevector changed from (⅜, 0, ⅜) to (0, ⅜, ⅜). These are related by exchange of the tetragonal axes. Both 32-site cells relaxed to the duplicate described above.
- **Saved v1.3 forces.** The integrated verifier rebuilt the two screens and seven representative decisions from the original signed-force arrays and baselines, excluding saved mesh measurements. All decisions agreed. All 16 measured force cells had identical fine-grid digests and counts. The largest 16³ minimum difference was 3.37 × 10⁻¹⁴ THz. Four coarse minima changed location. The largest independent Phonopy discrepancy was 1.39 × 10⁻¹³ THz. Each fresh v1.4 run also passed CPU replay and manifest checks.
- **Automatic limit.** On the screened three-site HoGa₂ example, the [planner](evidence/release-1.4-memory.json) took a median 0.306 ms over 51 warm calls. The GPU limited that run to 127 sites, allowing 42 whole copies or 126 sites and up to 8,064 force sites. Automatic and fixed-48 sampling both proposed 24, 6, 9 and 12 sites with the study seed. All 11 predictions against archived memory measurements reproduced Worker 17's estimates. The planner timing excludes loading, generation and evaluation.

## How to reproduce

The [comparison script](../experiments/release_comparison.py) accepts an extracted, trusted baseline and drives the CLI in each tree. Use the pinned environment, a cached checkpoint, one available GPU and a fresh output path. On Sartre, submit calculations through the bounded queue with the independent account watchdog active. The measurements ran serially in two-core jobs with an 8 GiB memory ceiling, no swap and an independent monitor of `/sys/fs/cgroup/user.slice/user-1001.slice/memory.current`.

```bash
baseline=$(mktemp -d)
git archive 5695ca2 | tar -x -C "$baseline"
python -m experiments.release_comparison --baseline "$baseline" --out results/paired
```

Use `--steps 1`, `2`, `3` or `4` to run one invocation in the prescribed order. Step 5 audits completed runs on CPU and produces `comparison.json`. Step 6 checks CUDA sampling against the original screens and writes `sampling.json`. Both need the full local output directories. The shipped JSON files summarize the results. Use `python -m experiments.check_memory --device cuda:0 examples/mp-1256` to repeat the planner checks. For a smaller CPU-only check, run the [mesh regression](mesh-benchmark.md#reproduction) with `--repeats 0`, or replay the [archived v1.3 demo](../demo/README.md).

## Scope and limitations

- Each timing is a single observation. The examples are small and have different verification costs. ZrIr took 182 relaxation updates in v1.3 and 202 in v1.4. HoGa₂ took 257 in each. GPU floating-point variation, system load and batch composition can alter trajectories and decisions near cutoffs. These observations cannot establish a general speedup.
- The [mesh study](mesh-benchmark.md) measured an 11.3% reduction in mesh time over five cases. The [adaptive audit](adaptive-verification.md) preserved 158 strict and five tolerance-only groups across 404 archived representatives. It avoided 215 larger-cell checks and changed 33 rejection diagnoses. The smaller cell cannot distinguish every two-cell conflict. These worker measurements have different denominators and cannot be added to predict end-to-end savings.
- The [budget study](supercell/README.md) reported identical fixed-48 CPU proposals and no-draw reasons on 237 validation parents. Its physical pilot used an earlier four-copy policy. A larger automatic budget can increase total time. Graph density can change on relaxation and memory forecasts cannot guarantee a job will fit. No new large-scale study was run.
- Strict means nonnegative frequencies on the sampled primary grids after all qualification checks. Even 64³ can miss a small negative near Γ. An optional `pusher verify RUN --extra-q` report is independent of the primary labels. No DFT or finite-temperature stability follows from these tests.
