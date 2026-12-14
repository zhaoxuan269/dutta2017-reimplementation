# Dutta et al. (PacificVis 2017) · 3D scalar field demo

This repository contains an independent Python implementation of the scalar-grid method described by [Dutta et al. (PacificVis 2017)](https://soumyadutta-cse.github.io/papers/PVis17.pdf). We built it to study statistical data summarization as a baseline for spatial field reconstruction. We worked from the published paper and had no access to the authors’ source code. Numerical agreement with their implementation remains unverified.

The demo builds a summary of a small synthetic volume, saves it, and reconstructs the volume from the saved summary alone. It runs on CPU with NumPy and SciPy. No downloads of datasets or model weights are required.

## Quick start

From the repository root, run these commands in a fresh Python environment. We tested them on Windows with Python 3.13.5.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_codec
python validate_synthetic.py --output results/run1
```

Use a new output directory for each run. The script refuses to overwrite an existing directory. SciPy may warn about small samples during the tests. See [implementation choices](AUDIT.md) for details.

## What to check

The input is a sphere on a linear ramp, stored as a 12 × 14 × 16 array in Z, Y, X order. The demo initializes SLIC with 4 × 4 × 4 blocks. The partitions can change shape as their centers move.

| Output under `results/run1/` | Contents |
| --- | --- |
| `summary.bin` | Region distributions, normalization metadata and compressed voxel labels |
| `source.npy` | Synthetic input, used for evaluation |
| `reconstruction_R*_seed*.npy` | Six reconstructed fields from two sampling protocols and three seeds |
| `report.json` | Per-run errors, timings and a breakdown of serialized bytes |

The script checks that decoding the saved summary matches decoding the in-memory summary for every seed and realization count. To verify one result in a separate Python session, run the following from the repository root.

```python
import numpy as np
from codec import load, reconstruct

summary = load("results/run1/summary.bin")
field = reconstruct(summary, runs=20, seed=10)
np.testing.assert_array_equal(field, np.load("results/run1/reconstruction_R20_seed10.npy"))
print(field.shape)  # (12, 14, 16)
```

On our test system, all 48 regions of this example selected single Gaussians. The unit tests also exercise the three-component mixture fit on bimodal samples. For seed 10 the example yielded 33.50 dB with one realization and 36.24 dB with 20. These are synthetic checks with a fixed PSNR range of 1, separate from the paper’s SNR results.

## Scope of the comparison

This demo isolates the single-volume reference implementation. In our separate full-volume comparison, **b6** and **b3** denote initial SLIC block widths of 6 and 3 voxels along each axis. We used b6 on PD and Vortex and also tested b3 on Vortex. **R20** means averaging 20 independently sampled scalar fields voxel by voxel before evaluation. We averaged the resulting quality metrics over seeds 10, 11 and 12.

The full-volume experiments additionally used separate subdomains, an accelerated implementation and packed summaries. This repository omits the datasets, full-volume pipeline and rendering code. Running the demo alone cannot regenerate those comparison tables. See [AUDIT.md](AUDIT.md) for the mapping between the paper and this demo.

## Citation

Please cite the original method when using this implementation.

Soumya Dutta, Jonathan Woodring, Han-Wei Shen, Jen-Ping Chen and James Ahrens. [Homogeneity Guided Probabilistic Data Summaries for Analysis and Visualization of Large-Scale Data Sets](https://soumyadutta-cse.github.io/papers/PVis17.pdf). IEEE Pacific Visualization Symposium (PacificVis), 2017.
