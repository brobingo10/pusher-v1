# Supercell budget benchmark

Worker 17 measured these budgets before integration. See the [v1.4 comparison](../release-1.4.md) for matched end-to-end timing and the [memory model](memory.md) for the current automatic limit.

The automatic policy increased the variety of generation cells in this validation set. **The physical pilot found two strict daughters at each of the four budgets.** It provides no evidence of a higher discovery rate. Use [the CLI settings](../cli.md#supercell-budget) to match the historical 48-site study or explore a larger period.

The original comparison used `--max-force-sites 6144` for the 16, 48, auto and 96 arms. Its auto ceiling was 96 sites. The [large-parent runs](#large-parent-inputs) labeled `8192` used a 128-site ceiling. All auto arms here targeted four parent copies with a 48-site floor. **These results predate [hardware-aware selection](memory.md).** The commands below pin the original limits for reproduction on a device with sufficient memory.

## Verified discoveries

Each arm used the same five screened inputs, two requested LowK draws per input, study seed 29 hashed with the parent ID, and the v1.3 variable-cell and phonon protocols. Four inputs admitted proposals in each arm. The fifth was a 54-site repeat of the first crystal, included to test the size boundary. A zero-proposal case contributes zero discoveries and zero daughter force evaluations. Counts are per-parent distinct representatives, summed over inputs. A strict representative passed the energy, relaxation, agreement and harmonic checks with all four retained minima nonnegative. The qualified count includes tolerance-only results.

| Budget | Draws | Qualified | Strict | Nominal atom evaluations | Strict per million | Wall s | CPU s | Peak RSS GiB | CUDA allocated / reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 8 | 4 | 2 | 474,057 | 4.22 | 143.61 | 167.55 | 2.619 | 7.532 / 7.711 |
| 48 | 8 | 3 | 2 | 644,486 | 3.10 | 213.04 | 249.49 | 2.580 | 9.007 / 9.279 |
| auto | 8 | 3 | 2 | 531,883 | 3.76 | 201.58 | 236.97 | 2.568 | 9.007 / 9.279 |
| 96 | 8 | 3 | 2 | 531,915 | 3.76 | 197.25 | 232.78 | 2.625 | 9.007 / 9.279 |

The table below shows actual generation sizes in draw order. Each arm found one strict HoGa₂ and one strict Cs₄O₃ representative. For auto the Cs₄O₃ result came from the 14-site draw. The 56-site and 64-site relaxations did not converge. Both Ba₃TiF₁₂ attempts under auto exited before phonon verification, which saved work. The common peak for 48, 96 and auto came from the 24-site HoGa₂ run. Fixed 96 and auto drew the same sizes on this panel. Small differences in CUDA trajectories, convergence steps and wall times should not be used to rank them. Larger allowed cells can be much more expensive when they do reach verification.

| Input | Parent sites | 16 | 48 | auto and 96 |
| --- | ---: | --- | --- | --- |
| mp-1256 · HoGa₂ | 3 | 12, 6 | 24, 6 | 24, 6 |
| mp-1226757 · CdHg₂ | 3 | 12, 9 | 24, 9 | 24, 9 |
| mp-1105918 · Cs₄O₃ | 14 | 14, 14 | 14, 14 | 56, 14 |
| mp-1215038 · Ba₃TiF₁₂ | 16 | 16, 16 | 32, 16 | 64, 16 |
| HoGa2-332 · repeated mp-1256 | 54 | — | — | — |

The two small parents are regression fixtures. The 14- and 16-site parents were chosen from the validation set for tractable neighbor counts and schedules that exercise the new range. Selection used parent properties and proposal sizes. Each physical report was independently rechecked with `pusher.verify` on CPU. The pilot covers four distinct compositions and one seed. Neither its absolute yield nor the cost ranking should be extrapolated to the full validation set.

**Across budgets**, the [v1.3 grouping rule](../../pusher/deduplication.py) identified three distinct structures among all nine strict results, including the separate 108-site test below. All four budgets recovered the same Cs₄O₃ structure. Fixed 48, auto and fixed 96 recovered the same HoGa₂ structure. Fixed 16 recovered a different HoGa₂ structure. The [pairwise comparisons](matches.json) include energy, lattice and displacement checks. Group member numbers index the zero-based labels array. This is a comparison within the measured panel. Novelty against external crystal databases was outside this study.

## Search coverage

The CPU survey used all 237 stationary saddles in the validation partition of release `6345bb63e6f7f31c`, with one to 20 parent sites and four draws requested per parent. A covered parent produced at least one draw. Cells count distinct integer generation matrices within each parent. A repeated draw in one cell adds no cell credit. These are proposal metrics only.

| Budget | Covered | Draws | Cells | Draws >48 | Total proposed sites | Wall s | CPU s | Peak RSS GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 185 | 740 | 574 | 0 | 8,222 | 21.02 | 21.77 | 0.597 |
| 48 | 228 | 912 | 845 | 0 | 20,536 | 33.76 | 35.31 | 0.614 |
| auto | 228 | 912 | 863 | 53 | 22,024 | 34.58 | 36.23 | 0.615 |
| 96 | 233 | 932 | 883 | 222 | 29,847 | 68.32 | 70.03 | 0.637 |

All 18 additional cells under auto came from the 37 parents with 13–20 sites. For these parents the 48-site and automatic budgets each covered 36, with 113 and 131 distinct cells respectively. Auto proposed cells larger than 48 sites for 35 parents. Fixed 96 covered all 37 and sampled 137 cells in this subgroup. Across the full panel fixed 96 cost about twice as much sampling time as fixed 48.

For a separate compatibility check, the original v1.3 checkout (`5695ca2`) and the new `--max-sites 48` produced identical CPU LowK proposals and no-draw reasons on all 237 inputs. The SHA-256 of the parent-ID to digest map was `c650063c35f95be955c0be5ea87c1c8ae9744918570b8eb81609fa76c107d9e3`. Each per-parent digest covers `[draws, reason]` from `pusher.sampling.sample`. Both JSON levels use sorted keys and compact separators. Run metadata now includes the budget settings.

## Large parent inputs

The [54-site input](HoGa2-332.vasp) repeats the supplied HoGa₂ cell 3 × 3 × 2. Its primary catalog has 12 unstable eigenspaces of order two, 38 of order four and 336 of order eight. The smallest compatible cell therefore needs 108 sites. Fixed 48 excludes the parent. The four-copy policy requests 216 sites, but the original 6,144-site force limit admits 96, so it cannot double this parent. The 8,192-site force limit raises the cap to 128. Four CPU draws produced four 108-site proposals spanning three distinct cells in 0.66 s at 0.742 GiB peak RSS. These four draws were a separate sampling test.

A separate **one-draw physical run** with the 8,192-site force limit reached a [strict HoGa₂ daughter](HoGa2-daughter.cif) at −12.92 meV/atom relative to its expanded parent. Its 108-site start reduced to a 12-site primitive cell. The calculation retained 2,916- and 6,912-site force cells and covered 294,912 q points per full grid. The four retained minima were +0.10621, +0.05293, +0.10642 and +0.05313 THz. The run cost 716,724 nominal atom evaluations, 532.39 wall seconds and 893.08 CPU seconds. Peak RSS was 2.606 GiB, peak CUDA allocation 18.568 GiB and peak CUDA reservation 21.264 GiB.

The [physical comparison](matches.json) matched this result to the 16-site budget's daughter from the original three-site parent. The larger representation enabled the search from the repeated input but yielded no additional distinct structure in this comparison. The one-draw schedule has no deterministic first-draw anchor, so this measurement is separate from the two- and four-draw panels.

The independent [50-site calcium gallate input](mp-3080.vasp) did not qualify as a saddle. Its full-grid minima were +0.06988 and +0.07003 THz. It contributes a screening measurement only. The [screen records](screens.json) include input hashes and the 3³ and 4³ force-cell results. Both screens used raw structures and included the first force call after model loading. Each screen was performed once and reused across applicable budgets.

| Input | Force sites | Decision | Wall s | Peak RSS GiB | CUDA allocated / reserved GiB |
| --- | --- | --- | ---: | ---: | ---: |
| mp-3080 · 50 sites | 1,350 / 3,200 | No parent instability | 330.07 | 2.523 | 12.998 / 14.986 |
| HoGa2-332 · 54 sites | 1,458 / 3,456 | Stationary saddle | 335.15 | 2.624 | 9.867 / 11.258 |

The smaller crystal used more GPU memory. Site count controls the size of the force system, while the actual neighbor graph and activation checkpointing affect the memory per site.

## Force memory at fixed density

To separate the cost of verification from early relaxation exits, we repeated the same HoGa₂ geometry at several sizes and displaced one atom by 0.01 Å along x in the 4³ force cell. Each row measures three independent force evaluations on the same graph with a warm calculator and an empty allocator cache before each size. Times are medians of the [three calls](force.jsonl). RSS is the cumulative process high-water mark.

| Generation sites | Force sites | Directed edges | Median s | Peak RSS GiB | CUDA allocated / reserved GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 192 | 8,448 | 0.054 | 2.522 | 2.075 / 2.129 |
| 12 | 768 | 33,792 | 0.088 | 2.522 | 7.161 / 7.318 |
| 24 | 1,536 | 67,584 | 0.180 | 2.522 | 9.380 / 9.670 |
| 48 | 3,072 | 135,168 | 0.393 | 2.522 | 8.812 / 10.076 |
| 72 | 4,608 | 202,752 | 0.600 | 2.522 | 13.031 / 14.926 |
| 96 | 6,144 | 270,336 | 0.828 | 2.522 | 17.249 / 19.719 |
| 108 | 6,912 | 304,128 | 0.943 | 2.522 | 19.358 / 22.121 |

Doubling the generation cell from 48 to 96 roughly doubled both force-call time and GPU allocation. At 48 sites the graph crossed the 115,000-edge interaction checkpoint threshold. Recomputing activations helps explain the slight drop in allocated memory from 24 to 48 sites. Memory also depends on the potential, density, device and backend. A dense graph can still exceed available memory at a fixed force-site limit.

A separate [128-site measurement](force-128.json) used a 2 × 2 × 2 repeat of the 16-site screened Ba₃TiF₁₂ parent (mp-1215038). Its 8,192-site force graph had 266,240 directed edges. Across three force calls the median was 0.946 s, with 17.488 GiB peak CUDA allocation and 19.502 GiB peak reservation. This tests a single force calculation at 128 sites. Full verification and denser crystals may require more memory.

## Measurement details

- The machine used an AMD Ryzen Threadripper PRO 9955WX, one NVIDIA GeForce RTX 5090 for physical runs, Python 3.12, PyTorch 2.10.0+cu128, TACE 0.2.0 and two Torch CPU threads. Independent jobs on the shared host can affect timings. Each arm ran in a separate Linux process. The [measurement archive](measurements.json.gz) includes package versions, protocol and checkpoint hashes, seeds, input digests, per-parent timings and sizes, no-draw reasons, report hashes, draw outcomes, strict minima and full-precision strict endpoints.
- Wall and process CPU times are summed over parents. Timers include screened input reads and sampling. Physical timers also include writing evidence, relaxation, deduplication, force measurements and the built-in replay. Model loading, initial CUDA warm-up, raw screening, the separate CPU check and plotting are excluded. Timings are single observations. Nominal work follows [v1.3 accounting](../../pusher/variable.py) for successful backend calls including expanded references, relaxation, rebuilds, reduction trials and phonons. Retries and parent screens are separate.
- Peak RSS is the maximum process high-water mark from Linux `ru_maxrss`. CUDA peaks are PyTorch allocated and reserved memory, including the resident model. The allocator cache was emptied and counters reset between parents. These numbers exclude driver and other processes' GPU allocations. Memory values use binary GiB. A graph-size preflight may decline work on a different GPU. It never changes the sampled distribution.
- The [summary CSV](summary.csv) is generated from the archive. Blank discovery fields identify sampling-only measurements. The full signed-force archives and model weights are separate. See [source attribution](../../THIRD_PARTY_NOTICES.md) for the input datasets.

## Reproduce

From the checkout, inspect the shipped benchmark with the standard library.

```bash
python -m experiments.summarize_budget docs/supercell/measurements.json.gz
```

For a rerun, use the [locked installation](../../README.md#quick-start), the [local release](../training.md) with its sibling `data/` directory, and a fresh output root. Cache the pinned TACE checkpoint first. The physical steps require CUDA. The two local structure files suffice for the independent screens. Keep the folder basename for each parent because it sets the study seed.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
dataset=../02_dataset_creation
root=results/budget
for policy in 16 48 auto 96
do
    python -m experiments.supercell_budget --snapshot "$dataset/release" \
        --max-sites "$policy" --parent-copies 4 --max-force-sites 6144 --out "$root/sample/$policy"
done
for id in HoGa2-332 mp-3080
do
    python -m experiments.screen_budget "docs/supercell/$id.vasp" --out "$root/$id"
done
for policy in 16 48 auto 96
do
    python -m experiments.supercell_budget --physical --samples 2 \
        --max-sites "$policy" --parent-copies 4 --max-force-sites 6144 --out "$root/physical/$policy" \
        examples/mp-1256 tests/fixtures/lowk/mp-1226757 \
        "$dataset/data/mp-1105918" "$dataset/data/mp-1215038" "$root/HoGa2-332"
done
for policy in 48 auto
do
    python -m experiments.supercell_budget --max-sites "$policy" --parent-copies 4 --max-force-sites 6144 \
        --out "$root/stress/$policy" "$root/HoGa2-332"
done
python -m experiments.supercell_budget --max-sites auto --parent-copies 4 --max-force-sites 8192 \
    --out "$root/stress/8192" "$root/HoGa2-332"
python -m experiments.supercell_budget --physical --samples 1 --max-sites auto \
    --parent-copies 4 --max-force-sites 8192 --out "$root/extended/8192" "$root/HoGa2-332"
python -m experiments.summarize_budget --collect "$root" "$root/measurements.json.gz" > "$root/summary.csv"
python -m experiments.summarize_budget "$root/measurements.json.gz" --matches "$root/matches.json"
python -m experiments.force_budget > "$root/force.jsonl"
python - "$dataset/data/mp-1215038/parent.json" > "$root/force-128.json" <<'PYTHON'
import sys
from pathlib import Path
from experiments.force_budget import measure
from pusher.artifacts import load
from pusher.physics import atoms

measure(atoms(load(Path(sys.argv[1]))["geometry"]), [(2, 2, 2)])
PYTHON
```
