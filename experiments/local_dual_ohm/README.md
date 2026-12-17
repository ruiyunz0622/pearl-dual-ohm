# Local Dual-OHM for deterministic multiplayer games

[Open the executed notebook](Local_Dual_OHM.ipynb) · [All grid evaluations](results/grid.csv) · [PEARL replication](results/replication_36.csv) · [Five-player results](results/five_player.csv)

Each player updates its own action against the last broadcast. Local Dual-OHM retains its previous forward step and its iteration counter when the opponents' actions refresh. Both algorithms exchange the same information. The primary metric is the **operator residual** at the last communicated profile. Smaller is better.

## 1. Nonlinear two-player family

![Fixed games, grid maxima and reference slopes](figures/rotation.png)

[Two-panel PDF](figures/rotation.pdf) · [Panel (b) only](figures/grid_maxima.pdf) · [Maximizing games and starts](results/maxima.csv)

We extended the original seven budgets through 4,096 exchanges with runs at 8,192 and 16,384. The two methods use the same 101 games and two starts at every budget, with five steps per exchange and a step size of 1/320. Panel (a) fixes the initial point at (1, 0). The two fastest falling curves leave the plotting range at 2,048 and 16,384 rounds, respectively. The raw table retains those values. Panel (b) maximizes separately over 101 parameters and two unit starts. Dashed lines show reference slopes only.

| Exchanges | PEARL-GD | Local Dual-OHM |
|---:|---:|---:|
| 64 | 0.41772 | 0.65915 |
| 128 | 0.29235 | 0.43331 |
| 256 | 0.20636 | 0.27288 |
| 512 | 0.14434 | 0.16676 |
| 1,024 | 0.10179 | 0.09739 |
| 2,048 | 0.07158 | 0.05416 |
| 4,096 | 0.05061 | 0.02886 |
| 8,192 | 0.03582 | 0.01494 |
| 16,384 | 0.02531 | 0.00763 |

PEARL-GD leads at the four smaller budgets. Local Dual-OHM leads at all five tested budgets from 1,024 onward. From 1,024 to 4,096 exchanges the two maxima fall by factors of 2.01 and 3.37, respectively. From 4,096 to 16,384 exchanges the corresponding factors are 2.00 and 3.78. Local Dual-OHM has a 69.84% smaller maximum at 16,384 exchanges. These are finite-grid observations. The maximum relative difference from the earlier 401-point grid is 0.209% at the four budgets available for comparison.

## 2. Five-player PEARL benchmark

At 5,000 exchanges the residuals depend strongly on the step size. The two rightmost columns use the same step and the same number of gradient calls within each row. The first result column uses the step recommended in the PEARL paper.

| Local steps | Gradients per player | PEARL-GD, original step | PEARL-GD, shared step | Local Dual-OHM, shared step |
|---:|---:|---:|---:|---:|
| 1 | 5,000 | 4.51180 | 51.36635 | 18.90105 |
| 5 | 25,000 | 4.73187 | 51.36667 | 18.89881 |
| 20 | 100,000 | 4.77872 | 51.36673 | 18.89839 |

Local Dual-OHM has the smaller residual at the shared step. PEARL-GD with its original step has the smallest residual in every row. The three Local Dual-OHM results are below the theoretical upper bound of 53.36. The observed benefit of increasing the number of local steps is minimal here.

### Comparing the two methods across communication budgets

![Five-player residuals using the two theoretical step sizes](figures/five_player_rounds.png)

[Figure 2 (PDF)](figures/five_player_rounds.pdf) · [All measured residuals](results/five_player_rounds.csv)

Each player takes five local steps per round. PEARL-GD uses the step size in the original paper. Local Dual-OHM uses the step from Corollary 1. Each positive budget starts a fresh Local Dual-OHM run because its coefficients depend on the horizon. Both methods start from the same profile.

PEARL-GD has the smaller residual at all 20 positive budgets from 250 through 5,000 rounds. At 5,000 rounds its residual is 4.73, compared with 18.90 for Local Dual-OHM. These endpoints are the first and last residuals in the middle row above.

### Check against Figure 2(a) in the PEARL paper

![The six relative squared distance curves and their relative errors against the published values](figures/pearl_replication.png)

Only this check uses the relative squared distance. Over 36 author checkpoints the maximum absolute difference is 0.00012633 and the maximum relative difference is 0.5881%. The regenerated game constants [differ slightly](results/constants.csv) from the archive. The plot reproduces the trend, with a small remaining numerical discrepancy. Its exact cause is unresolved.

## Reproduction

Keep the notebook, inputs and this directory together. The default path uses NumPy, pandas, Matplotlib and Jupyter. From this directory, with the dependencies in the repository's requirements file installed, run

```sh
python3 -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=120 Local_Dual_OHM.ipynb
```

The notebook includes independent checks of the iteration and writes CSV, PNG and vector PDF outputs. The executed version records its software versions. The main computation works offline with the stored coefficients. The optional input generator uses PyTorch.

**Data sources.** The [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2025/file/8258e815fa93aa59441ad526cc828c53-Paper-Conference.pdf#page=9) and [official supplement](https://papers.nips.cc/paper_files/paper/2025/hash/8258e815fa93aa59441ad526cc828c53-Abstract-Conference.html) by T. Yoon, S. Choudhury and N. Loizou specify the game. The 36 reference values come from their archived NPv8 results, checked against the published figure. The fixed input in `inputs/pearl_game.npz` was regenerated from seed 1024 following their NPv8.py and model.py, using NumPy 1.26.4, OpenBLAS 0.3.21 and PyTorch 2.3.0. The notebook includes the small symmetry correction applied to the stored float32 means. The prior 401-point maxima are from an earlier project run.
