# Figure 3 data and computation

| File | Contents |
| --- | --- |
| `fig3_haar_by_dimension.csv` | The plotted Haar results over 35 prime-power dimensions. There are 139 distinct $(d,L)$ pairs. The $d=4,L=5$ result is shared by the fixed $L=5$ and matched $L=d+1$ series. |
| `fig3_haar_per_measurement.csv` | All 13,900 contributing Haar measurements. Each plotted value averages the 100 rows with the same $(d,L)$. Measurement IDs are zero-based. |
| `fig3_mub_by_dimension.csv` | One complete MUB per plotted dimension, with the three numerical results and the exact mean anisotropy and Fisher floor. The floor estimate is from the first search using the starts shared with the Haar measurements. |
| `haar_full_dimension_text_checks.csv` | The 99 integer dimensions from 2 through 100 used for the numerical statements in the main text and End Matter. Columns report the $L=5$ MSE and floor estimate and the $L=55$ floor estimate. |

The MSE and anisotropy of each measurement are means over the same 1,000 sampled states at its dimension. The Fisher floor upper estimate is the smallest Fisher eigenvalue found in an 800-start search. For Haar measurements at $d=2,L=3$, the ensemble mean MSE diverges, so it is blank in the plotted summary. Finite-sample MSE values remain in the measurement table.

`run_fig3.py` uses the scientific kernels in the sibling `fig2` directory. Keep both directories when copying the code. Run `python run_fig3.py --help` to see the arguments. Specify the dimensions, a nonnegative seed, and a new output directory. For Haar measurements, also specify the basis counts as integers or `d+1`. Use the `mub` or `both` measurement type to include complete MUBs at prime-power dimensions. The number of Haar measurements, the sample and candidate pool sizes, the number of starts, and worker count can be adjusted.

At each dimension, the program uses common sampled states and farthest-point starts for all measurements. A given Haar measurement ID uses prefixes of the same Haar basis sequence across basis counts. The program writes the corresponding Figure 3 table schemas for the requested runs. The bundled tables are the archived paper results. An independent run can vary with the random seed and numerical library versions.
