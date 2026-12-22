# Demonstrating Pusher 1.3 with ZrIr

Play [the 49-second video](Pusher-ZrIr.mp4) full screen. It has on-screen explanations and no audio, so you can talk over it. The terminal output comes from one recorded run with cached TACE-OAM-L weights on an RTX 5090. Generation took 70 seconds and plays at 4× speed. CPU verification took 7 seconds and plays at 2×. The [final comparison](ZrIr-phonons.png) also works as a standalone slide.

## Presenter notes

| Time | What to point out |
| --- | --- |
| 0:00 | “The starting crystal has two atoms. Its lowest signed frequency is −2.23 THz, which signals an unstable mode.” |
| 0:04 | “With one command, Pusher follows soft modes and relaxes four proposals at zero pressure.” |
| 0:13 | “The first proposal looks like a 32-atom structure. Reducing its cell reveals the same four-atom crystal as the second proposal. We only need to check three distinct candidates.” |
| 0:24 | “Draw 002 is 51.07 meV per atom below the parent. Draw 004 also lowers the energy, but the two force cells disagree about its stability.” |
| 0:30 | “We can replay the saved forces on a CPU and check additional wavevectors. This candidate passes both tests.” |
| 0:41 | “See where the parent dips below the red line? The daughter has no negative branches on this path, and all four grid checks pass.” |

The conclusion concerns **harmonic stability under TACE on the sampled wavevectors**. The plots follow selected paths. The table reports minima over the full tested grids after removing the three translations at Γ. The primary minimum is +0.1038 THz. The additional probes reach +0.0129 THz. Further work would be needed to establish DFT or finite-temperature stability.

## Show the CLI

The video and slide need no installation. Both terminal demos work with Pusher 1.4. The replay uses archived v1.3 evidence. A fresh run uses the 48-site budget with adaptive verification. Run these commands from the directory containing the `demo/` folder. The script finds the project's `.venv` or uses `pusher` on your PATH. Use a terminal at least 86 columns wide. The commands below enable color for the demo only.

**On a laptop or login node**, present the exact recorded calculation and recheck it on CPU. This uses no GPU, model download or network access.

```bash
env -u NO_COLOR bash demo/show.sh --replay
```

**On a CUDA machine**, run diagnostics, generate a fresh set of candidates and verify them. To avoid downloading 318 MiB during the presentation, run `pusher doctor --download` beforehand in the same environment.

```bash
env -u NO_COLOR bash demo/show.sh
```

Both modes print the working directory and save to a new `results/demo-*/ZrIr/` on each invocation. Live runtimes and numerical results can vary. The recorded command itself is `pusher generate ZrIr.cif` from a directory containing [the input](ZrIr.cif). The launcher adds an explicit output path so it can verify the correct run every time.

## Show the files

Open `summary.csv` to compare original and reduced atom counts. The recorded winner is in `stable/daughter-002.cif` and `stable/daughter-002.POSCAR`. The two plots are `phonons/parent.png` and `phonons/draw-002.png`. The run also includes `plan.json`, `report.json`, `extra-q.json` and the force records used for verification. To inspect everything without Pusher, unpack [the complete recorded run](ZrIr-evidence.tar.gz) in an empty directory.
