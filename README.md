# pearl-dual-ohm

Code for the PEARL-Dual-OHM project: combining Dual-OHM (Yoon and Loizou, *Direct Acceleration of Stochastic Root-Finding Without Variance Reduction and Regularization*) with PEARL-SGD (Yoon, Choudhury and Loizou, *Multiplayer Federated Learning: Reaching Equilibrium with Less Communication*). Deterministic case only so far.

## Contents

| Path | What it is |
| --- | --- |
| `experiments/bad_example_worst_case.ipynb` | Worst-case squared operator residual after R rounds on the two-player bad example, PEARL-SGD vs Algorithm 2 (tau = 1, step size 1/ell). Executed, with outputs. |
| `paper/` | NeurIPS-format paper draft on Algorithm 2 (LaTeX sources and compiled PDF). See `paper/README.md`, including how to connect Overleaf. |

## Running

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace experiments/bad_example_worst_case.ipynb
```

The notebook is deterministic and runs in about a minute.
