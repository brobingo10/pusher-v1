# TACE-OAM-L

The parent encoder uses [TACE by Zemin Xu](https://github.com/xvzemin/tace/tree/81f65a4c188bd09cec8d1419388f7afdcc1b6fd0) under its [MIT license](https://github.com/xvzemin/tace/blob/81f65a4c188bd09cec8d1419388f7afdcc1b6fd0/LICENSE.md). The [TACE-OAM-L foundation weights](https://huggingface.co/xvzemin/tace-foundations/tree/aa4a36a9f6a4d68d3090c0b568a7d42b8b4ef7d9) are distributed separately by xvzemin under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pusher takes the pretrained representation before the property readout and adds its own phonon adapter and velocity network.

# DiffCSP

The frozen species embedding in `pusher_model/weights/flow.pt` originates from the DiffCSP MP-20 checkpoint. Its upstream MIT license follows.

MIT License

Copyright (c) 2023 Rui Jiao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

# Structure and training data

The following CC BY 4.0 sources supplied structures for the Pusher TACE collection. Pusher fixed the lattice, relaxed, displaced and relabelled the structures with the pinned potential. The original source labels do not determine the Pusher decisions.

- Hrushikesh Sahasrabuddhe et al., [Materials Project Harmonic Phonon Dataset v1.2](https://doi.org/10.5281/zenodo.24510482). The HoGa₂ example is mp-1256. The included POSCAR and [mp-3080](docs/supercell/mp-3080.vasp) are original decompressed files. The [54-site HoGa₂ benchmark](docs/supercell/HoGa2-332.vasp) is a 3 × 3 × 2 repeat of mp-1256 with sites grouped by species. The screened parent, archived test cases and example daughters are derived records. The training subset includes mp-89.
- 李文考, [PhononBench-MP40 V1](https://doi.org/10.57760/sciencedb.38735), Science Data Bank. The training subset includes mp-2647103, mp-1227075 and mp-1172831. The budget benchmark includes mp-1105918 and mp-1215038.
- The ZrIr CIF (mp-1017541) is from the Materials Project parent set distributed with the [Pusher inference prototype](https://github.com/brobingo10/pusher-inference).
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) applies to the attributed datasets. Follow the upstream terms for the respective software, weights and data.

For v1.1, Pusher relabelled displacements and descendants under simultaneous site and cell relaxation at zero pressure on TACE-OAM-L. The new flow and selector use the training partition of variable-cell release `d555a692e64e14af`, derived from the credited structure sources. The repository includes Pusher's fitted parameters and training code. The full dataset and external TACE weights are separate.

# LowK validation example

The mp-1226757 CdHg₂ structure comes from the PhononBench-MP40 V1 source credited above. The validation fixture includes a TACE-screened parent, transformed LowK displacements, expanded references and variable-cell trajectories. The HoGa₂ example uses the mp-1256 source above. Both are derived records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
