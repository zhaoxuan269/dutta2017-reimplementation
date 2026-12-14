# Implementation choices for the CPU demo

Section and figure references refer to the [PacificVis 2017 manuscript](https://soumyadutta-cse.github.io/papers/PVis17.pdf). The settings in the last column describe this code. They do not establish the authors’ exact experimental configuration.

| Stage | Paper | Demo choices |
| --- | --- | --- |
| Partitioning | §4.3, Eq. (2). SLIC with local search and a weighted spatial and scalar distance. | Initial width 4 voxels per axis, spatial weight 0.1, global min–max scaling, unit voxel spacing. |
| Model selection | §5, Algorithm 1. Use a normality test to choose a Gaussian or a Gaussian mixture. | SciPy’s D’Agostino–Pearson test at significance 0.05. Use one Gaussian for fewer than 8 values and zero variance for a constant region. For 8–19 values the test can be inaccurate. |
| Mixture fitting | §§5–6. Three components fitted by expectation maximization. | Equal initial weights and common population variance. Start at quantiles 1/6, 1/2 and 5/6. If tied, use minimum, midrange and maximum. Variance floor 1e-10. |
| Reconstruction | §6, Fig. 3(d). Draw samples and average realizations. Reported SNR gains level off around 20 runs. | One draw per voxel per realization. Compare R1 and R20 with seeds 10, 11 and 12. The paper does not establish R20 as a universal setting. |
| Storage | §6. Store distribution parameters and compressed spatial labels. | The demo calls `save` with a JSON header and zlib-compressed little-endian uint16 labels. The byte count includes framing, metadata, parameters and labels. The optional `save_packed` has a different binary layout. |

## Stopping rules and boundaries

The code keeps partial edge blocks and clips inclusive search windows to the grid. Spatial offsets are divided by their respective initial block lengths. Ties go to the lower cluster ID. A voxel outside every moving search window retains its previous assignment. An uncovered voxel at initialization raises an error. Empty centers stay fixed during iteration.

SLIC requires stable labels and L2 changes of at most 1e-4 for both normalized positions and scalar centers, within 100 iterations. EM stops at an absolute change in mean log likelihood of at most 1e-7, with at most 5,000 evaluations. Both stages raise an error on nonconvergence. The single-volume implementation supports at most 65,536 initial centers.

## Reading the metrics

The demo evaluates all voxels. PSNR uses a fixed reference range of 1. The random generator is NumPy PCG64. For the same seed, R1 uses the first realization of R20. The decoder samples actual values, averages before inverse scaling and does not clip the result. A Gaussian draw can fall outside the input range.

The serialized summary contains all data needed to sample a field. Supply the same seed and number of realizations to repeat a particular field in the tested environment. The synthetic check and unit tests validate this implementation internally. They cannot verify agreement with the original authors’ code.
