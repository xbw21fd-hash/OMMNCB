# Figure 2 data and computation

`fig2_haar_d32_accuracy_count.csv` contains the 21 numerical points in Figure 2. `fig2_haar_d32_per_measurement.csv` contains the corresponding 2,100 measurement-level results. Each measurement-level value is the smallest Fisher eigenvalue found in an 800-start search and gives a numerical upper estimate of the Fisher floor. Measurement IDs are zero-based. For each basis count $L$, the 100 estimates are averaged to obtain $\hat{\eta}_L$. The figure plots $L$ against the inverse accuracy $1/(1/2-\hat{\eta}_L)$.

`run_fig2.py` independently runs the same method at $d=32$ using a caller-supplied seed. Each measurement ID reuses the prefix of a single Haar basis sequence across the requested basis counts. All measurements share a set of starting states selected by greedy farthest-point sampling from a common Haar-state pool. The search jointly optimizes the state and a unit tangent with L-BFGS-B, using decreasing smoothing parameters. Each retained minimum is checked against the unsmoothed real score matrix.

Use `python run_fig2.py --help` for the command-line options. Supply the basis counts, a nonnegative seed, and a new output directory. The candidate-pool size, number of starts, number of measurements per count, and number of parallel workers are configurable. The program writes the two CSV schemas above to the output directory.

The bundled CSVs are the values used for the paper. A new run generates its own Haar bases and starting states. Results can vary with the seed and numerical library versions. Increasing the number of parallel workers also increases the memory needed for large basis counts.
