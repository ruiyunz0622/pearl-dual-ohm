"""E3b and E3c: examples taken from the two source papers.

E3b  The n-player quadratic game of the PEARL-SGD paper (Section 4.1 / Appendix D.1), at three
     coupling strengths L_B in {1, 10, 100} (10 is the paper's value). mu > 0 in all of them;
     the ratio ell/mu grows with L_B.
E3c  Experiment 2 of the Dual-OHM paper (finite-sum cocoercive operator with a null space),
     read as a 4-player game. mu = 0: strong monotonicity fails, so the PEARL-SGD theorem does
     not apply, while Theorems A and B do.

Both methods use the theoretical step alpha * tau = 1/ell with the exact ell. 10 seeds each
(a seed draws both the game and the starting point). y = ||F(s_R)||^2 / (ell^2 e0^2).
"""
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import (FIGURES, INK, MUTED, STYLE, finite_sum_cocoercive_game, pearl_quadratic_game,
                  run_alg2, run_pearl, save_json, sq_residual, style_axes)

R_GRID = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
TAUS = [1, 5, 20]
SEEDS = list(range(10))
Rv = np.array(R_GRID, dtype=float)


def run_instance(game, s0):
    K = game.constants()
    ell = K["ell"]
    xs = game.nearest_equilibrium(s0)
    e0sq = float((s0 - xs) @ (s0 - xs))
    assert np.linalg.norm(game.F(xs)) < 1e-8 * (1 + np.linalg.norm(game.F(s0)))      # B3: an equilibrium
    out = {"constants": K, "e0": float(np.sqrt(e0sq)), "pearl": {}, "alg2": {}}
    for tau in TAUS:
        alpha = 1 / (tau * ell)
        traj = run_pearl(game, s0, alpha, tau, R_GRID[-1], checkpoints=R_GRID)
        out["pearl"][str(tau)] = [sq_residual(game, traj[R]) / (ell**2 * e0sq) for R in R_GRID]
        out["alg2"][str(tau)] = [sq_residual(game, run_alg2(game, s0, alpha, tau, R)) / (ell**2 * e0sq)
                                 for R in R_GRID]
    return out


def summarize(instances):
    """Medians and ranges over seeds, bound checks, and where the ranking flips."""
    summ = {}
    for tau in TAUS:
        P = np.array([inst["pearl"][str(tau)] for inst in instances])
        A = np.array([inst["alg2"][str(tau)] for inst in instances])
        cB = 4.0 if tau == 1 else 16.0
        wins = (A < P).sum(axis=0)                     # number of seeds where Algorithm 2 is better
        summ[str(tau)] = {
            "pearl_median": np.median(P, 0), "pearl_min": P.min(0), "pearl_max": P.max(0),
            "alg2_median": np.median(A, 0), "alg2_min": A.min(0), "alg2_max": A.max(0),
            "alg2_wins_out_of_%d" % len(instances): wins,
            "median_ratio_pearl_over_alg2": np.median(P / A, 0),
            "thmA_holds": bool(np.all(P <= 4 / (Rv + 1))),
            "thmB_holds": bool(np.all(A <= cB / (Rv + 1) ** 2)),
            "max_pearl_over_thmA": float((P / (4 / (Rv + 1))).max()),
            "max_alg2_over_thmB": float((A / (cB / (Rv + 1) ** 2)).max()),
            "alg2_median_x_Rp1sq": np.median(A, 0) * (Rv + 1) ** 2,
        }
    return summ


def panel(ax, summ, tau, title):
    s = summ[str(tau)]
    cB = 4 if tau == 1 else 16
    ax.loglog(Rv, 4 / (Rv + 1), color=MUTED, lw=1, ls="--", label="Thm A (PEARL upper): 4/(R+1)")
    ax.loglog(Rv, cB / (Rv + 1) ** 2, color=MUTED, lw=1, ls="-.", label=f"Thm B (Alg. 2 upper): {cB}/(R+1)$^2$")
    for key in ("pearl", "alg2"):
        ax.fill_between(Rv, s[key + "_min"], s[key + "_max"], color=STYLE[key]["color"], alpha=0.18, lw=0)
        ax.loglog(Rv, s[key + "_median"], **STYLE[key])
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.set_xlabel("communication rounds R")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    style_axes(ax)


# =============================================================================
# E3b
# =============================================================================
t0 = time.time()
LEVELS = [1.0, 10.0, 100.0]
e3b = {"R": R_GRID, "taus": TAUS, "seeds": SEEDS, "levels": {}}
for L_B in LEVELS:
    instances = []
    for seed in SEEDS:
        rng = np.random.default_rng(1024 + seed)
        game = pearl_quadratic_game(rng, L_B=L_B)
        s0 = rng.standard_normal(game.d)
        instances.append(run_instance(game, s0))
    consts = {k: float(np.median([i["constants"][k] for i in instances])) for k in ("mu", "L", "L_max", "ell")}
    consts["ell_over_mu"] = consts["ell"] / consts["mu"]
    consts["L2_over_mu (the paper's ell)"] = consts["L"] ** 2 / consts["mu"]
    consts["b1_holds_all_seeds"] = bool(all(i["constants"]["b1_own_blocks_symmetric"]
                                            and i["constants"]["b1_own_blocks_psd"] for i in instances))
    e3b["levels"][f"L_B={L_B:g}"] = {"median_constants": consts, "summary": summarize(instances),
                                     "instances": instances}
    print(f"E3b L_B={L_B:g}: mu={consts['mu']:.3f} L={consts['L']:.2f} ell={consts['ell']:.1f} "
          f"ell/mu={consts['ell_over_mu']:.0f}  ({time.time()-t0:.0f}s)", flush=True)
save_json("e3b_pearl_quadratic_game.json", e3b)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
for ax, L_B in zip(axes, LEVELS):
    lev = e3b["levels"][f"L_B={L_B:g}"]
    panel(ax, lev["summary"], 1, rf"$L_B$ = {L_B:g}   ($\ell/\mu \approx$ {lev['median_constants']['ell_over_mu']:.3g}),  $\tau$ = 1")
axes[0].set_ylabel(r"$\|F(s_R)\|^2 / (\ell^2 e_0^2)$")
for ax in axes:
    ax.set_ylim(1e-16, 3)
fig.suptitle("E3b. PEARL paper's 5-player quadratic game at three coupling strengths (median and range over 10 seeds)",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(FIGURES / "e3b_pearl_quadratic_game.png", dpi=170)
plt.close(fig)

# =============================================================================
# E3c
# =============================================================================
instances, spec = [], []
for seed in SEEDS:
    rng = np.random.default_rng(4096 + seed)
    game = finite_sum_cocoercive_game(rng)
    s0 = 10 * rng.standard_normal(game.d)
    ev = np.linalg.eigvalsh(game.H)
    spec.append({"lambda_min": float(ev[0]), "smallest_nonzero": float(ev[1]), "lambda_max": float(ev[-1])})
    instances.append(run_instance(game, s0))
    print(f"E3c seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
e3c = {"R": R_GRID, "taus": TAUS, "seeds": SEEDS, "spectrum": spec,
       "median_constants": {k: float(np.median([i["constants"][k] for i in instances])) for k in ("mu", "L", "L_max", "ell")},
       "b1_holds_all_seeds": bool(all(i["constants"]["b1_own_blocks_symmetric"] and i["constants"]["b1_own_blocks_psd"]
                                      for i in instances)),
       "summary": summarize(instances), "instances": instances}
save_json("e3c_finite_sum_cocoercive.json", e3c)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
for ax, tau in zip(axes, TAUS):
    panel(ax, e3c["summary"], tau, rf"$\tau$ = {tau}")
axes[0].set_ylabel(r"$\|F(s_R)\|^2 / (\ell^2 e_0^2)$")
fig.suptitle(r"E3c. Dual-OHM paper's finite-sum cocoercive operator as a 4-player game, $\mu$ = 0 (median and range over 10 seeds)",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(FIGURES / "e3c_finite_sum_cocoercive.png", dpi=170)
plt.close(fig)


# ---- console summary -----------------------------------------------------------------
def show(name, summ):
    for tau in TAUS:
        s = summ[str(tau)]
        wins_key = [k for k in s if k.startswith("alg2_wins")][0]
        print(f"  {name} tau={tau:2d}: Thm A holds {s['thmA_holds']} (max value/bound {s['max_pearl_over_thmA']:.3g}), "
              f"Thm B holds {s['thmB_holds']} (max {s['max_alg2_over_thmB']:.3g})")
        print("     R                 : " + " ".join("%9d" % R for R in R_GRID))
        print("     PEARL median      : " + " ".join("%9.2e" % v for v in s["pearl_median"]))
        print("     Alg. 2 median     : " + " ".join("%9.2e" % v for v in s["alg2_median"]))
        print("     median PEARL/Alg2 : " + " ".join("%9.2e" % v for v in s["median_ratio_pearl_over_alg2"]))
        print("     Alg. 2 wins (of 10): " + " ".join("%9d" % v for v in s[wins_key]))
        print("     Alg2 med*(R+1)^2  : " + " ".join("%9.3f" % v for v in s["alg2_median_x_Rp1sq"]))

for L_B in LEVELS:
    show(f"E3b L_B={L_B:g}", e3b["levels"][f"L_B={L_B:g}"]["summary"])
print("E3c spectrum (seed 0):", spec[0], "| ell median:", e3c["median_constants"]["ell"])
show("E3c", e3c["summary"])
