# Experiment A. Does predicting opponents save communication?

PEARL-Dual-OHM project · Deterministic quadratic games · 7 December 2026

**All four self-checks passed.** The original search covered 96 configurations and 7,872 stride trials. Every selected first hit was reproduced by literal local updates. The [executed notebook](experiment_a.ipynb) runs the experiment and displays the figures. The [summary](results/summary.json) covers the original grid. The [G3 follow-up](results/g3_caps.json) compares both step limits and verifies all 24 first hits.

## 1. Question

| Question | Comparison | Observation on these instances |
|---|---|---|
| A. Does prediction reduce rounds at the same local budget? | Vary coupling in G2 and check a five-player example in G4. | All three prediction rules reached the target sooner than PEARL where both reached it. At the strongest rotation, only the prediction rules reached it within budget. |
| B. Do more local steps help further? | Hold the game and prediction rule fixed in G3. Count both exchanges and gradient steps. | With the relaxed step limit, only M1 saved rounds from 5 to 20 steps (41 to 39). M2 and M3 gained no further savings. All four methods used more gradients. |
| C. Which prediction rule uses the fewest rounds? | Compare the three schedules at each local budget in G3. Check whether the ranking carries over to G2 and G4. | The three-way tie at 5 steps depended on the original limit. With the relaxed limit the ramp led G3 at 5 and 20 steps. Full prediction led on the strongest rotations and the 0.8 rule led in G4. |

## 2. Model

Write $F(x)=Hx+a$, $H=D+K$. The diagonal blocks $D_i$ are the players' own Hessians. The diagonal blocks of $K$ are zero. Let $s_p$ be the synchronized point before round $p$, $s_{-1}=s_0$, and $h=\alpha\tau$ the stride. We count one exchange after all players complete $\tau$ local gradient steps in parallel.

At local step $j=1,\ldots,\tau$, every player forms the same reference $r_j=s_p+\theta_j(s_p-s_{p-1})$. Only the opponent blocks enter the coupling term. Stacking the local updates gives

$$
y_0=s_p,\qquad y_j=y_{j-1}-\alpha(Dy_{j-1}+Kr_j+a),\qquad s_{p+1}=y_\tau .
$$

| Method | $\theta_j$ | What player $i$ uses for its opponents |
|---|---:|---|
| M0 · PEARL | $0$ | The latest synchronized position |
| M1 · Ghost ramp | $j/\tau$ | A fraction of the last displacement, increasing to the full displacement |
| M2 · Algorithm 3 | $1$ | The same extrapolated endpoint throughout the round |
| M3 · Constant 0.8 | $0.8$ | A fixed 80% of the displacement added to the current position |

M1 implements the cumulative reading of [Zindari et al., Appendix G, Algorithm 4](https://arxiv.org/pdf/2501.14652#page=43). We start the ghost at the latest synchronized point and advance it **before** each gradient evaluation. The printed indices and initialization are ambiguous. We did not verify the authors' code. At $\tau=1$, M1 and M2 are identical. In the first round all four methods use the same opponent positions.

| Game | Construction | Purpose |
|---|---|---|
| G1 · Pure bilinear | Two scalars, $D=0$, $K_{12}=1$, $K_{21}=-1$, zero offset, $s_0=(1,0)$. | Check stability boundaries only. |
| G2 · Rotation | Two scalars, $D=I$, $K_{12}=b$, $K_{21}=-b$, $b=1,3,10,30,100$. Same offset and start as G1. | Isolate the effect of interaction strength at fixed own curvature. |
| G3 · Spread own curvature | Two 10-dimensional players. Each $D_i=Q_i\,\mathrm{diag}(\lambda)Q_i^\top$ has ten geometrically spaced eigenvalues from 1 to 100. $K_{12}=U\,\mathrm{diag}(\sigma)V^\top=-K_{21}^\top$ has ten singular values from 1 to 10. | Test whether local work can absorb a wide range of own curvatures. |
| G4 · PEARL quadratic | [PEARL, Section 4.1 and Appendix D.1](https://arxiv.org/pdf/2501.08263), using the [repository generator](../alg2_numerics/core.py). Five players, ten coordinates each, 100 terms averaged, own spectral endpoints 0.01 and 1, $L_B=10$. | Check the same comparison on a higher-dimensional game from the source paper. |

G3 uses NumPy's default generator with seed 767, sign-normalized Gaussian QR draws in the order $Q_1,Q_2,U,V$, then independent standard normal vectors $a,s_0$. G4 uses **literal seed 0** for the generator and draws a standard normal $s_0$ from the same stream immediately afterward. The older E3b script adds 1024 to the seed index, so its index 0 is a different draw. [design.json](results/design.json) records each full matrix, offset, block partition and start.

## 3. Design and purpose

1. **Hold the instance fixed.** Use $\tau=1,5,20$ and the same initial point for every method and stride on an instance. The methods only differ in the prediction schedule.
2. **Tune each method separately.** Set $L=\|H\|_2$ and $L_{\max}=\lambda_{\max}(D)$. Search 60 geometrically spaced strides from $10^{-4}/L$ through $\tau/L_{\max}$, enforcing $\alpha\le 1/L_{\max}$. G1 instead ends at $2/|b|$. Using the same local step for every method could favor a method with a particular stability region.
3. **Refine the two quantities separately.** Add 12 log-spaced interior points between the two neighbors of the best coarse stride, using a one-sided interval at an endpoint. If no trial reached the target, center this refinement at the smallest spectral radius. Add ten geometric bisections between the largest stable sample and its next neighbor. If no edge is bracketed, sample ten interior points in the first or last coarse interval as appropriate. Each search has 82 distinct strides.
4. **Measure the first hit.** At every integer round compute $r_p=\|F(s_p)\|_2/\|F(s_0)\|_2$. Stop at $r_p\le10^{-6}$ (reached), $r_p>10^6$ (diverged), or 200,000 rounds (not reached). The threshold uses the norm, not its square. A timeout need not mean instability. We keep non-hits in the raw records. If every stride fails, the best stride, rounds, work and contraction are null.
5. **Count communication and compute.** Choose the smallest first-hit count $R$ over all sampled strides. Ties go to the smaller stride. Charge $\tau R$ local gradients **per player** for that run. For $m=\lceil R/5\rceil$, the reported tail factor is $(r_R/r_{R-m})^{1/m}$, the geometric mean of the last $m$ residual ratios. It describes this trajectory and need not equal its spectral radius. Search and offline residual evaluations are excluded from the work counts.

### G3 follow-up on the local step limit

Repeat only G3 with the original $\alpha\le 1/L_{\max}$ and the relaxed $\alpha<2/L_{\max}$, where $L_{\max}=100$ up to roundoff. Use the largest float64 value below $2/L_{\max}$ as the relaxed endpoint. The upper bound controls the local own-block step. The coupled round can still be unstable. Keep the seed, matrix, start, stopping rule and 60 + 12 + 10 search budget fixed. The new upper endpoint moves the log grid, so the two 82-point searches need not sample the same strides.

To separate a change in admissible steps from a change in sampling, pool both grids for each method and budget and apply each limit to that same pool. Also check 150 evenly spaced values of $\alpha L_{\max}$ from 1.850 to 1.999 at $\tau=1$ for each method. The 600 diagnostic trials are separate from the primary comparisons. The original and relaxed searches each cover 12 configurations and 984 trials. All 12 original winners matched the archived round and work counts and their strides agreed to numerical precision. Literal local updates reproduced all 24 first hits. G1, G2 and G4 retain their original results.

### Computing and checking a round

The synchronized state can be evaluated in blocks without skipping any stopping checks. Center at $x^*=-H^{-1}a$. For $T=I-\alpha D$, start with $A_0=I$, $B_0=0$, then compute

$$
A_j=T A_{j-1}-\alpha(1+\theta_j)K,\qquad
B_j=T B_{j-1}+\alpha\theta_j K.
$$

The map on the stacked present and previous errors is $M=\begin{bmatrix}A_\tau&B_\tau\\I&0\end{bmatrix}$. Given $n$ consecutive states, multiplying them by $M^n$ generates the next $n$ states. We double the block size up to 1,024 and scan the residuals in order. The solver uses float64. [core.py](core.py) also implements the local steps directly, both by player and stacked.

**Stable stride** means the largest tested $h$ for which $\rho(M)<1$. A star in the table indicates that the search cap was stable, so the stability boundary may lie higher. For G2 M0, the equivalent exact test is $(1-\alpha)^\tau>(b^2-1)/(b^2+1)$. We use this comparison directly because at $b=1$ a radius strictly below one can round to one in float64. The raw field `rho` retains the computed eigenvalue estimate. Stability concerns eventual convergence, while the reported $R$ concerns the first observed tolerance crossing.

## 4. Self-check results

The driver stops if any required check fails. See [checks.py](checks.py) and [checks.json](results/checks.json).

| Check | Observed result |
|---|---|
| 1. M0 against the existing PEARL routine | **Pass.** All 288 synchronized points matched byte for byte across the eight instances, three budgets and 12 rounds. |
| 2. M1 versus M2 at one local step | **Pass.** All 600 points matched byte for byte. The full per-stride records also matched for all eight games at this budget. |
| 3. G1 stability boundaries | **Pass.** All nine positive analytical boundaries lay within their refined brackets. M0 had no positive stable stride for any budget. The largest absolute discrepancy was $4.94\times10^{-5}$ or less. |
| 4. Matrix round against independent player-by-player steps | **Pass.** Across 864 random input pairs, maximum relative error was $1.96\times10^{-15}$ against a tolerance of $10^{-10}$. |

For G1, $\beta=h|b|$. The upper boundary for constant $\theta>1/2$ satisfies $\beta_{\max}^2=(2\theta-1)/[(2\theta+1)\theta^2]$. With no own curvature, the M1 weights average to $(\tau+1)/(2\tau)$, giving $\beta_{\max}=2\tau/[(\tau+1)\sqrt{2\tau+1}]$. These formulas are used only for validation.

| G1 rule | $\tau=1$ | $\tau=5$ | $\tau=20$ |
|---|---:|---:|---:|
| M1, sampled / formula | 0.577338 / 0.577350 | 0.502470 / 0.502519 | 0.297470 / 0.297474 |
| M2, sampled / formula | 0.577338 / 0.577350 | 0.577338 / 0.577350 | 0.577338 / 0.577350 |
| M3, sampled / formula | 0.600473 / 0.600481 | 0.600473 / 0.600481 | 0.600473 / 0.600481 |

**Additional verification.** Of the 96 searches, 90 had a hit. We [replayed all 90 selected strides](results/replay.json) from the original uncentered starts with literal local steps and recovered every first-hit round. The other six searches were G1 M0 and G2 M0 at $b=100$, each at three budgets. Across all 7,872 trials, including G1, 4,241 reached the target, 1,995 diverged and 1,636 ran out of rounds.

## 5. Results by question

### A. At the same local budget, does prediction save rounds?

![Figure 1. G2 rounds versus coupling on log-log axes, with separate panels for one, five and twenty steps.](figures/fig1_g2_rounds.png)

**G2.** The difference depends on the rotation strength. At $b=1$ and $\tau=5$, M0 took 40 rounds, M1 took 19, M2 took 24 and M3 took 21. At $b=30$ and the same budget, M0 took 24,883 rounds and M2 took 49. At $b=100$ all three prediction rules reached the target, while no tested PEARL stride did. Crosses in Figure 1 indicate censored searches.

| $b$ | $\tau$ | M0 | M1 | M2 | M3 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 40 | 24 | 24 | 21 |
| 1 | 5 | 40 | 19 | 24 | 21 |
| 1 | 20 | 40 | 20 | 24 | 21 |
| 3 | 1 | 263 | 34 | 34 | 31 |
| 3 | 5 | 263 | 51 | 34 | 31 |
| 3 | 20 | 263 | 64 | 31 | 30 |
| 10 | 1 | 2,777 | 40 | 40 | 79 |
| 10 | 5 | 2,778 | 206 | 42 | 79 |
| 10 | 20 | 2,777 | 316 | 40 | 80 |
| 30 | 1 | 24,886 | 43 | 43 | 131 |
| 30 | 5 | 24,883 | 533 | 49 | 132 |
| 30 | 20 | 24,885 | 1,205 | 51 | 132 |
| 100 | 1 | No hit | 51 | 51 | 164 |
| 100 | 5 | No hit | 999 | 50 | 164 |
| 100 | 20 | No hit | 4,240 | 54 | 164 |

**Why the PEARL non-hit is plausible.** For G2, let $q=1-(1-\alpha)^\tau$. A PEARL round multiplies the norm by $\sqrt{(1-q)^2+b^2q^2}$. This follows by summing the geometric own updates and using the orthogonality of a 90-degree rotation. Minimizing the square gives $q=1/(1+b^2)$ and a best possible factor $b/\sqrt{1+b^2}$. At $b=100$ this requires at least 276,325 rounds to reach the target, even with continuous step tuning. This calculation explains the limit of the budget. It is not an extra measurement.

**G4.** All three predictors beat PEARL at every matched budget. With 20 steps, the counts were 26,268 for PEARL, 1,250 for the ramp, 556 for Algorithm 3 and 530 for the 0.8 rule. The 0.8 rule also led at one and five steps. At one step it already took only 534 rounds. The difference between 534 and 530 comes at a rise from 534 to 10,600 gradient steps per player.

| G4 local budget | M0 | M1 | M2 | M3 |
|---:|---:|---:|---:|---:|
| 1 | 26,270 | 558 | 558 | 534 |
| 5 | 26,268 | 699 | 559 | 542 |
| 20 | 26,268 | 1,250 | 556 | 530 |

### B. Does increasing the local budget save further rounds?

**G3 on the same draw.** The original limit was binding for all four methods at one and five steps. Every relaxed winner at those budgets used a step above the old limit. At 20 steps all four relaxed winners were already feasible under the original limit. Each column below uses the best of 82 tested strides per configuration. Work counts gradients per player.

| $\tau$ | Method | Original $R$ | Relaxed $R$ | Original $\tau R$ | Relaxed $\tau R$ | Relaxed best $\alpha L_{\max}$ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | M0 | 384 | 206 | 384 | 206 | 1.9105 |
| 1 | M1 | 367 | 185 | 367 | 185 | 1.9490 |
| 1 | M2 | 367 | 185 | 367 | 185 | 1.9490 |
| 1 | M3 | 368 | 186 | 368 | 186 | 1.9490 |
| 5 | M0 | 123 | 122 | 615 | 610 | 1.0330 |
| 5 | M1 | 73 | 41 | 365 | 205 | 1.7664 |
| 5 | M2 | 73 | 53 | 365 | 265 | 1.3741 |
| 5 | M3 | 73 | 47 | 365 | 235 | 1.5494 |
| 20 | M0 | 125 | 125 | 2,500 | 2,500 | 0.2657 |
| 20 | M1 | 40 | 39 | 800 | 780 | 0.4707 |
| 20 | M2 | 54 | 54 | 1,080 | 1,080 | 0.3419 |
| 20 | M3 | 47 | 47 | 940 | 940 | 0.3912 |

![Figure 2. Original and relaxed G3 round counts at one, five and twenty steps.](figures/fig2_g3_rounds.png)

**From 1 to 5 steps.** With the original limit, Algorithm 3 (M2) went from 367 to 73 rounds and from 367 to 365 gradients per player. The roughly 80% communication saving at nearly constant work depended on that limit. With the relaxed limit, M2 went from 185 to 53 rounds and from 185 to 265 gradients. That saves 132 exchanges (71.4%) at a cost of 80 additional gradients per player (43.2%).

**From 5 to 20 steps.** Under the original limit all three predictors saved rounds. Under the relaxed limit only the Ghost ramp (M1) improved, from 41 to 39 rounds, while its work rose from 205 to 780 gradients. M2 went from 53 to 54 rounds and from 265 to 1,080 gradients. M3 stayed at 47 rounds and M0 went from 122 to 125. The data give no evidence of further communication savings for M2 at 20 steps.

![Figure 3. G3 gradient counts per player under both local step limits.](figures/fig3_g3_work.png)

**Grid sensitivity.** At 20 steps M1 took 40 rounds on the original grid and 39 on the relaxed grid. The 39-round stride $h\approx0.094134$ also satisfies the old bound $h\le0.20$. On the pooled candidates both limits give 39. All other pooled counts agree with their respective primary columns.

At one step the relaxed grid gives M0 206 rounds at $\alpha\approx0.019105$. The independent rerun reported 205 and agreed on the other 11 counts. The [finer check](results/g3_tau1_probe.json) gives 206, 205 and 204 rounds at $\alpha\approx0.0191,0.0192,0.0193$ respectively. The best counts on that diagnostic grid were 204, 184, 184 and 185 in M0–M3 order. Differences of one or two rounds can depend on where the grid lands.

### C. Which prediction rule uses the fewest rounds?

**On G3**, M1 and M2 coincide at one step. At five steps the original limit produced a three-way tie at 73. The relaxed limit separated M1 (41), M3 (47) and M2 (53). At 20 steps the same ordering held under both limits.

**Across games**, the order changed. At $b=100$ in G2, M1 went from 51 to 999 to 4,240 rounds as the budget increased. M2 took 51, 50 and 54 rounds. At $b=1$, M1 led for five and 20 steps. In G4, M3 led throughout. Small differences of a few rounds should be interpreted in light of the finite grids.

### G3 and G4 measurements under the original limit

[View the formatted table](figures/table_g3_g4.png). The star marks a stable search cap. The last column estimates residual contraction over the final fifth of the selected run. The local step count is per player. All strides are $h=\alpha\tau$.

| Game | $\tau$ | Rule | Largest stable $h$ | $R$ | Best $h$ | $\tau R$ | Tail factor |
|---|---:|---|---:|---:|---:|---:|---:|
| G3 | 1 | M0 | 0.01\* | 384 | 0.01 | 384 | 0.9723763 |
| G3 | 1 | M1 | 0.01\* | 367 | 0.01 | 367 | 0.9696587 |
| G3 | 1 | M2 | 0.01\* | 367 | 0.01 | 367 | 0.9696587 |
| G3 | 1 | M3 | 0.01\* | 368 | 0.01 | 368 | 0.9700598 |
| G3 | 5 | M0 | 0.05\* | 123 | 0.05 | 615 | 0.9194024 |
| G3 | 5 | M1 | 0.05\* | 73 | 0.05 | 365 | 0.8512954 |
| G3 | 5 | M2 | 0.05\* | 73 | 0.05 | 365 | 0.8545293 |
| G3 | 5 | M3 | 0.05\* | 73 | 0.05 | 365 | 0.8513237 |
| G3 | 20 | M0 | 0.1143102 | 125 | 0.05006738 | 2,500 | 0.9185148 |
| G3 | 20 | M1 | 0.1159388 | 40 | 0.09167864 | 800 | 0.7452902 |
| G3 | 20 | M2 | 0.08449868 | 54 | 0.06775035 | 1,080 | 0.8137684 |
| G3 | 20 | M3 | 0.09702961 | 47 | 0.07944135 | 940 | 0.7667683 |
| G4 | 1 | M0 | 0.004079716 | 26,270 | 0.002055496 | 26,270 | 0.9994643 |
| G4 | 1 | M1 | 0.03683305 | 558 | 0.03571654 | 558 | 0.9823479 |
| G4 | 1 | M2 | 0.03683305 | 558 | 0.03571654 | 558 | 0.9823479 |
| G4 | 1 | M3 | 0.0388598 | 534 | 0.03750816 | 534 | 0.9805609 |
| G4 | 5 | M0 | 0.004082431 | 26,268 | 0.002106905 | 131,340 | 0.9994647 |
| G4 | 5 | M1 | 0.03654965 | 699 | 0.03274617 | 3,495 | 0.9809276 |
| G4 | 5 | M2 | 0.03710791 | 559 | 0.03590412 | 2,795 | 0.9823769 |
| G4 | 5 | M3 | 0.03916467 | 542 | 0.03725098 | 2,710 | 0.9807759 |
| G4 | 20 | M0 | 0.004083255 | 26,268 | 0.002071268 | 525,360 | 0.9994644 |
| G4 | 20 | M1 | 0.03179367 | 1,250 | 0.02251527 | 25,000 | 0.9888416 |
| G4 | 20 | M2 | 0.03715904 | 556 | 0.03657952 | 11,120 | 0.9802453 |
| G4 | 20 | M3 | 0.0392234 | 530 | 0.03808916 | 10,600 | 0.9804301 |

## 6. What the experiment shows and what it does not show

These runs distinguish the effect of predicting opponents at a fixed local budget from the effect of increasing that budget. The two effects can differ even on the same game. G4 showed large savings from prediction, but raising M1's budget from one to 20 steps more than doubled its round count. In G3, M2 saved rounds from one to five steps under both limits. Its apparent further gain at 20 steps disappeared when we relaxed the limit.

- All games are deterministic and quadratic. G3 and G4 each use one draw. This experiment provides no proof of convergence, universal ranking, stochastic guarantee or estimate of variability across seeds.
- G1 validates the implementation only. M1 is conditional on the stated reading of Ghost-SGDA. Algorithm 2 is outside the comparison.
- Results are minima over finite grids with a first-hit criterion. The search cannot certify a globally optimal stride, sustained accuracy after the first hit or the exact stability boundary. Similar counts may change under a finer grid.
- The cost model counts synchronized exchanges and local gradients. It does not measure elapsed training time, network traffic, offline diagnostics or the cost of finding good steps.

### Reproduction and files

From this directory, use Python 3.13.12 and the [pinned packages](requirements.txt). The [environment record](results/environment.json) gives the recorded platform, versions and thread settings. The reference run used four worker processes with one BLAS thread each. Set `EXPERIMENT_WORKERS=1` for serial execution. The scripts require the sibling PEARL implementation in this repository.

```bash
python3 -m pip install -r requirements.txt
bash run_all.sh --checks-only
bash run_all.sh
```

For the follow-up alone, run `bash run_all.sh --g3-only`. It reads the archived G3 inputs and baseline, repeats both G3 searches and the diagnostic, and redraws Figures 2 and 3. The full command repeats all four checks before running comparisons and includes the follow-up. The [notebook](experiment_a.ipynb) defaults to the G3 follow-up and reads the archived results for the other games. Set `G3_ONLY = False` to regenerate the entire experiment from this directory or the repository root. Floating-point values close to a boundary may vary with the numerical libraries.

| File | Contents |
|---|---|
| [core.py](core.py), [checks.py](checks.py) | Games, literal and matrix updates, stopping logic, validation and winner replay |
| [sweep.py](sweep.py), [experiment.py](experiment.py), [run_all.sh](run_all.sh) | Search, driver and command-line entry point |
| [g3_caps.py](g3_caps.py), [comparison and checks](results/g3_caps.json), [relaxed trials](results/G3_relaxed.json), [one-step diagnostic](results/g3_tau1_probe.json) | G3 under both limits, pooled comparisons, raw relaxed grid and supplemental trials |
| [plots.py](plots.py) | Figures and table from the saved summary |
| [G1](results/G1.json), G2 at [1](results/G2_b1.json), [3](results/G2_b3.json), [10](results/G2_b10.json), [30](results/G2_b30.json), [100](results/G2_b100.json), [G3](results/G3.json), [G4](results/G4.json) | Twelve searches per instance. Each contains the summary and 82 trials sorted by stride. |
| [Summary](results/summary.json), [design](results/design.json), [checks](results/checks.json), [replay](results/replay.json) | Selected runs, exact input arrays, validation evidence and first-hit verification |

Each trial records its stride, local step size, search stage, spectral radius, stability flag, stop status, stopping round, terminal residual ratio, start of the tail window, residual ratio there and geometric factor. The summary also records the upper edge neighbor, cap flag, number of tied winners and counts by status.
