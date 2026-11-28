# Figure 4 data and computation

`fig4_haar_by_basis_count.csv` contains the 120 numerical points in Figure 4. The six dimensions are $d=2,4,8,16,32,64$, and the basis counts are $L=5,10,\ldots,100$. The three reported metrics are the mean normalized asymptotic MSE, mean Fisher anisotropy, and mean Fisher floor upper estimate.

`fig4_haar_per_measurement.csv` contains the 12,000 measurements behind those points. For each pair $(d,L)$, average the three metrics over its 100 measurements to recover the summary row. Measurement IDs are zero-based. Each measurement uses 1,000 sampled states for MSE and anisotropy and 800 farthest-point starts for the Fisher floor search. The floor upper estimate is the smallest Fisher eigenvalue found in that search.

The archived results combine 89 newly computed pairs with 31 pairs reused from earlier Haar calculations. The reused pairs are $L=5,20,50,55,100$ at each of the six dimensions and $(d,L)=(64,65)$.

To run the same method, use the Haar mode of [`run_fig3.py`](../fig3/run_fig3.py), which uses shared kernels from `fig2`. Use `python ../fig3/run_fig3.py --help` from this directory for the command-line options. Specify the dimensions, basis counts, seed, and a new output directory. The program writes files with the Figure 3 names and the same column layouts as these Figure 4 tables. An independent run generates its own Haar measurements and starts from the supplied seed.
