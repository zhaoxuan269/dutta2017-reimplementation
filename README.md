# Dutta et al. (PacificVis 2017) — Reimplementation

This is an independent Python implementation of the probabilistic data summarization method proposed by Dutta et al. (2017).

**Homogeneity Guided Probabilistic Data Summaries for Analysis and Visualization of Large-Scale Data Sets**<br>
Soumya Dutta, Jonathan Woodring, Han-Wei Shen, Jen-Ping Chen, and James Ahrens.<br>
IEEE PacificVis 2017. [[Paper](https://soumyadutta-cse.github.io/papers/PVis17.pdf)]

This repository provides a lightweight demo for statistical summarization and reconstruction of 3D scalar fields.

## Features

- Homogeneity-guided 3D SLIC partitioning
- Gaussian and Gaussian mixture modeling
- Monte Carlo sampling-based reconstruction
- Compressed spatial label storage

## Usage

```bash
pip install -r requirements.txt

python validate_synthetic.py --output results/demo
```

The demo generates a synthetic 3D scalar field, constructs a statistical summary, and evaluates reconstruction quality.

## Notes

This implementation was independently developed from the published paper for research and baseline comparison purposes. We did not have access to the authors' original source code. Implementation details and assumptions are documented in [AUDIT.md](AUDIT.md).

## Citation

If you use this implementation in your research, please cite the original paper.
