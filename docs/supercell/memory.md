# Hardware-aware supercell selection

The [planner](../../pusher/budget.py) estimates the largest safe range of generation sizes. It constructs no candidate supercells and calls no potential. The default uses 85% of available GPU memory and 80% of available host RAM. See [CLI controls](../cli.md#supercell-budget) for fixed caps and memory headroom.

## Cost of planning

On a GeForce RTX 5090, each row below used 51 warm calls to `Session.budget` on the same in-memory screened parent. The timed work includes neighbor estimation, CUDA and operating-system queries, cap selection and reporting estimates. File I/O, CUDA initialization, sampling, and model loading are excluded. The process had a 6 GiB cgroup limit, with about 4.8 GiB available. The GPU had 30.86 GiB available. These are snapshots of one allocation.

| Parent | Neighbors/site | Median ms | p95 ms | Limiting resource | Cap | Largest whole cell |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| HoGa₂, 3 sites | 44 | 0.294 | 0.401 | VRAM | 127 | 126 |
| Ba₃TiF₁₂, 16 sites | 33 | 0.703 | 0.836 | RAM | 140 | 128 |
| HoGa₂, 54 sites | 44 | 0.743 | 0.891 | VRAM | 127 | 108 |

A separate two-draw CUDA sampling check on mp-1256 made one resource query for the search, no calculator calls and no new query on receipt replay. One preflight per raw screen or evaluation and the existing per-forward graph check protect against changes after planning.

## Accuracy on existing TACE measurements

The [stored comparisons](memory.json) report measured and predicted byte counts. The first eight cases use actual directed edge counts from the [single-force measurements](README.md#force-memory-at-fixed-density) used to set the coefficients. This is a fit check. The two raw screens use density estimates from the input crystals. The verified 108-site case uses the original HoGa₂ parent graph. The hardware check made no new TACE evaluations.

| Mean absolute percentage error | Allocated VRAM | Reserved VRAM | Peak RSS |
| --- | ---: | ---: | ---: |
| Eight force calls by size | 0.67% | 1.85% | 2.77% |
| Two parent screens and one verified run | 3.61% | 3.94% | 14.41% |
| All 11 records | 1.47% | 2.42% | 5.95% |

All 11 predictions met or exceeded the recorded peaks in each category. The largest RAM overestimate was 28.56% on the 108-site case (3.35 GiB predicted, 2.61 GiB measured). The estimator assumes an unreduced cell. This endpoint reduced to 12 primitive sites before verification. On the full runs the largest reserved VRAM error was 5.21%. The sample is small, and the single-force RSS values are process high-water marks shared across sizes. These results do not establish a general bound on memory use.

## Model and safeguards

- The [estimator](../../pusher/memory.py) counts directed neighbors within TACE’s 6 Å cutoff in a sample of up to 12 complete neighborhoods in the stored, center-ordered IFC graph. Periodic self-images count. The zero-distance self block is excluded. A density estimate from the cell volume supplies a fallback for raw inputs and a 90% lower bound for sparse archives. The result is rounded up.
- For a force graph with **m** atoms and **e** directed edges the allocation estimate is `400 MiB + 384 KiB × m + b KiB × e`. The edge coefficient is 202 through 900 atoms, 131 above 900 atoms, and 57 whenever the graph exceeds 115,000 edges. The switches correspond to product and interaction checkpointing. Estimated reservation is 1.04 times allocation or 1.15 with interaction checkpointing.
- Peak process RAM uses `2600 MiB + 4096 m + 256 e + 1024 n m` bytes, where **n** is the generation size. The last term budgets signed-force arrays, force constants and workspaces. It is omitted for an isolated force call. Planning charges the host baseline once before loading the calculator. Available memory uses Linux MemAvailable, cgroup v2 high and hard limits including ancestors, and any finite process address-space limit. CUDA headroom includes reusable allocator cache and avoids double-counting the resident model.
- The planner inverts the quadratic RAM bound and three linear CUDA regimes directly. For a parent of size **n**, it checks multiples of **27n** and **64n** separately. It can cross a checkpoint boundary only when all reachable smaller force cells fit. A gap between whole multiples may contain unsafe sizes that this parent cannot generate. This can give a larger cap than the original v1.4 rule, which checked every intermediate atom count. Existing plans without `budget_policy` replay with the original rule. The measurements above used that original planner.
- Variation in neighbor density after relaxation, accelerator versions, allocator fragmentation and concurrent jobs can still exhaust memory. The [live graph check](../../pusher/bounded.py) uses actual node and edge counts before TACE activations. A signed-force batch can retry with fewer systems. A single unsafe graph stops the calculation. The physical acceptance criteria are unchanged.

## Repeat the checks

From the source tree, run `python -m experiments.check_memory` for the archived comparison and the supplied three-site example. With a wheel installed elsewhere, pass `--source-root /path/to/pusher-source` to locate the same data. To time all three parents, supply the local release and the existing 54-site screened directory from the [earlier study](README.md#reproduce). No raw screen or model weights are needed.

```bash
python -m experiments.check_memory --device cuda:0 examples/mp-1256 \
    ../02_dataset_creation/data/mp-1215038 results/HoGa2-332
```
