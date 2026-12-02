# pearl-dual-ohm

Code for the PEARL-Dual-OHM project: combining Dual-OHM (Yoon and Loizou, *Direct Acceleration of Stochastic Root-Finding Without Variance Reduction and Regularization*) with PEARL-SGD (Yoon, Choudhury and Loizou, *Multiplayer Federated Learning: Reaching Equilibrium with Less Communication*). Deterministic case only so far.

## Contents

| Path | What it is |
| --- | --- |
| `experiments/alg2_numerics/` | Numerical experiments for Algorithm 2 (tau in {1, 5, 20}, step size alpha*tau = 1/ell): E0 checks of the round-operator lemma and Theorems A/B, E1-E2 on the two-player rotation game, E3b on the PEARL paper's quadratic game, E3c on the Dual-OHM paper's finite-sum cocoercive operator. Start with `REPORT.md` (in Chinese): design, derivations, results, analysis, figures. |
| `experiments/bad_example_worst_case.ipynb` | Worst-case squared operator residual after R rounds on the two-player bad example, PEARL-SGD vs Algorithm 2 (tau = 1, step size 1/ell). Executed, with outputs. |
| `paper/` | NeurIPS-format paper draft on Algorithm 2 (LaTeX sources and compiled PDF). See `paper/README.md`, including how to connect Overleaf. |

## Running

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace experiments/bad_example_worst_case.ipynb
```

The notebook is deterministic and runs in about a minute.

```
bash experiments/alg2_numerics/run_all.sh
```

Runs E0-E3 (fixed seeds, about 3 minutes) and rewrites `results/` and `figures/`.
