# Algorithm 2 numerical experiments

Deterministic experiments behind the paper in `paper/` (PEARL vs Algorithm 2, tau in {1, 5, 20}, step size alpha*tau = 1/ell with the exact ell).

| Experiment | Question | Script | Results | Figure |
| --- | --- | --- | --- | --- |
| E0 | Do the pen-and-paper results hold numerically for tau > 1? | `e0_checks.py` | `results/e0_checks.json` | none (pass/fail table) |
| E1 | Hardest rotation game for each budget R: 1/R vs 1/R^2 | `e1_e2_rotation.py` | `results/e1_rotation_family.json` | `figures/e1_rotation_family.png` |
| E2 | One fixed rotation game: on which budgets is Algorithm 2 better? | `e1_e2_rotation.py` | `results/e2_fixed_game_window.json` | `figures/e2_fixed_game_window.png` |
| E3b | Quadratic n-player game of the PEARL-SGD paper, three coupling strengths | `e3_paper_examples.py` | `results/e3b_pearl_quadratic_game.json` | `figures/e3b_pearl_quadratic_game.png` |
| E3c | Finite-sum cocoercive operator of the Dual-OHM paper (mu = 0) | `e3_paper_examples.py` | `results/e3c_finite_sum_cocoercive.json` | `figures/e3c_finite_sum_cocoercive.png` |

The notebook `experiments/alg2_numerical_experiments.ipynb` contains all of this in one self-contained file (design, code, outputs, analysis). This folder holds the same code as scripts, with the raw results saved to disk.

**`REPORT.md` (in Chinese) is the full write-up**: common setup, derivations needed by the experiments, design and results of each experiment, analysis of what the results mean, and limitations.

```
pip install -r requirements.txt
bash experiments/alg2_numerics/run_all.sh    # about 3 minutes, fixed seeds
```

`core.py` holds the games, the exact cocoercivity constant, three implementations of one round, and the two methods. `results/run_log.txt` is the console output of the last full run.
