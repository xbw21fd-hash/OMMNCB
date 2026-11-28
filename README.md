# Near-Optimal Multiparameter Pure-State Metrology with a Constant Number of Bases

This repository contains the numerical results and calculation code for Figures 1–4 of the paper.

| Figure | Results | Calculation |
| --- | --- | --- |
| **1. Fisher floor bounds** | [Haar lower bounds for $L=d+1$](fig1/fig1_haar_d_plus_1_floor_bounds.csv), evaluated at 53 dimensions | [Evaluate and compare Theorems 1–3](fig1/calculate_fig1_floor_bounds.py) |
| **2. Basis count versus inverse accuracy** | [21 plotted points](fig2/fig2_haar_d32_accuracy_count.csv) and [2,100 Haar measurement results](fig2/fig2_haar_d32_per_measurement.csv) at $d=32$ | [Run the floor searches](fig2/run_fig2.py) · [Fig. 2 notes](fig2/README.md) |
| **3. Dependence on dimension** | [Haar summary](fig3/fig3_haar_by_dimension.csv), [Haar measurement results](fig3/fig3_haar_per_measurement.csv), and [complete MUB results](fig3/fig3_mub_by_dimension.csv) at 35 prime-power dimensions | [Run the Haar or MUB calculations](fig3/run_fig3.py) · [Fig. 3 notes](fig3/README.md) |
| **4. Dependence on basis count** | [120 plotted combinations](fig4/fig4_haar_by_basis_count.csv) and [12,000 Haar measurement results](fig4/fig4_haar_per_measurement.csv) | [Run the Haar mode of the Fig. 3 program](fig3/run_fig3.py) · [Fig. 4 notes](fig4/README.md) |

The [full-dimension check table](fig3/haar_full_dimension_text_checks.csv) records the results behind the paper's numerical statements for $d=2,\ldots,100$. It includes the MSE and Fisher floor estimates for five Haar bases and the floor estimates for 55 Haar bases.

Keep the figure directories together when running the code. The Fig. 3 program uses the numerical kernels in `fig2`. The CSVs contain the results used in the paper. Independent simulations may vary with the random seed and numerical library versions.
