"""E0: numerical check of the pen-and-paper results for tau > 1.

Checks, on a random 3-player game (dims 2, 3, 4) satisfying B1 and B2:
  C1  Lemma 1      P(s) = s - alpha S_tau F(s)        literal simulation vs closed form
  C1' Lemma 1 with a nonlinear opponents' term g_i (B1 allows this; B2 is not needed)
  C2  stacked simulation = per-player simulation      (justifies the fast implementation)
  C3  Property 2   P is nonexpansive in the S_tau^{-1}-norm, and inequality (7)
  C4  Property 3   alpha tau/2 ||F(s)|| <= ||s - P(s)|| <= alpha tau ||F(s)||
  C5  Theorem A    plain PEARL stays under 2 E0 / (c (R+1))   and under 4 ell e0^2/(alpha tau (R+1))
  C6  Theorem B    Algorithm 2 stays under 8 E0/(alpha^2 tau (R+1)^2) and 16 e0^2/(alpha tau (R+1))^2
  C7  the exact formula for ell, against a direct search over random directions
"""
import numpy as np

from core import (AffineGame, S_tau, random_b1_game, round_closed_form, round_players,
                  round_stacked, run_alg2, run_pearl, save_json, sq_residual)

rng = np.random.default_rng(20261130)
TAUS = [1, 2, 5, 20]
report = {"checks": {}}

game = random_b1_game(rng)
K = game.constants()
ell, Lmax = K["ell"], K["L_max"]
report["game"] = {"dims": game.dims, **K}
print("game constants:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in K.items()})

# ---- C7: exact ell --------------------------------------------------------------
Z = rng.standard_normal((200000, game.d))
HZ = Z @ game.H.T
ratio = (HZ**2).sum(1) / (Z * HZ).sum(1)          # ||Hz||^2 / <z, Hz>  <= ell, with sup = ell
# the sup is attained on the top eigenvector of S^{-1/2} H^T H S^{-1/2}; check that direction too
S = 0.5 * (game.H + game.H.T)
w, V = np.linalg.eigh(S)
Sih = (V / np.sqrt(w)) @ V.T
ev, U = np.linalg.eigh(Sih @ game.H.T @ game.H @ Sih)
z_top = Sih @ U[:, -1]
attained = float((game.H @ z_top) @ (game.H @ z_top) / (z_top @ game.H @ z_top))
report["checks"]["C7_ell"] = {"ell_formula": ell, "max_ratio_random_directions": float(ratio.max()),
                              "ratio_at_extremal_direction": attained,
                              "pass": bool(ratio.max() <= ell * (1 + 1e-12) and abs(attained - ell) < 1e-9 * ell)}
print("C7  ell formula %.6f | max over random directions %.6f | at extremal direction %.6f"
      % (ell, ratio.max(), attained))

# ---- C1, C2: Lemma 1 and the stacked implementation --------------------------------
rows = []
for tau in TAUS:
    for label, alpha in [("alpha*tau*ell=0.5", 0.5 / (tau * ell)), ("alpha*tau*ell=1", 1 / (tau * ell)),
                         ("alpha*tau*ell=2", 2 / (tau * ell)), ("alpha=1.9/L_max (no step condition)", 1.9 / Lmax)]:
        e_closed = e_stacked = 0.0
        for _ in range(200):
            s = 3 * rng.standard_normal(game.d)
            lit = round_players(game, s, alpha, tau)
            scale = np.linalg.norm(lit - s) + 1e-300
            e_closed = max(e_closed, np.linalg.norm(lit - round_closed_form(game, s, alpha, tau)) / scale)
            e_stacked = max(e_stacked, np.linalg.norm(lit - round_stacked(game, s, alpha, tau)) / scale)
        rows.append({"tau": tau, "step": label, "max_rel_err_closed_form": e_closed,
                     "max_rel_err_stacked": e_stacked})
report["checks"]["C1_C2_lemma1"] = {"rows": rows,
                                    "pass": bool(max(r["max_rel_err_closed_form"] for r in rows) < 1e-9
                                                 and max(r["max_rel_err_stacked"] for r in rows) < 1e-9)}
print("C1  Lemma 1, max rel. error literal vs closed form: %.1e" % max(r["max_rel_err_closed_form"] for r in rows))
print("C2  stacked vs per-player, max rel. error:          %.1e" % max(r["max_rel_err_stacked"] for r in rows))

# ---- C1': nonlinear opponents' term ------------------------------------------------
# grad_i(y^i; x^{-i}) = A_i y^i + O_i tanh(x) + a_i  (O_i has a zero own-block, so this depends on x^{-i} only)
def grad_nl(i, yi, s):
    sl = game.slices[i]
    return game.H[sl, sl] @ yi + game.O[sl, :] @ np.tanh(s) + game.a[sl]

def F_nl(s):
    return game.D @ s + game.O @ np.tanh(s) + game.a

e_nl = 0.0
for tau in TAUS:
    alpha = 1 / (tau * ell)
    for _ in range(200):
        s = 3 * rng.standard_normal(game.d)
        lit = round_players(game, s, alpha, tau, grad_own=grad_nl)
        e_nl = max(e_nl, np.linalg.norm(lit - round_closed_form(game, s, alpha, tau, F=F_nl))
                   / (np.linalg.norm(lit - s) + 1e-300))
report["checks"]["C1prime_lemma1_nonlinear"] = {"max_rel_err": e_nl, "pass": bool(e_nl < 1e-9)}
print("C1' Lemma 1 with nonlinear coupling, max rel. error: %.1e" % e_nl)

# ---- C3: Property 2 -----------------------------------------------------------------
rows = []
for tau in TAUS:
    for c_step in [1.0, 2.0, 3.0]:                     # alpha*tau*ell; 3.0 is outside the proposition
        alpha = c_step / (tau * ell)
        if tau > 1 and alpha * Lmax > 1:               # weighted norm not available (Fact 2)
            rows.append({"tau": tau, "alpha_tau_ell": c_step, "skipped": "alpha*L_max > 1"})
            continue
        Sinv = np.linalg.inv(S_tau(game, alpha, tau))
        A = 3 * rng.standard_normal((10000, game.d))
        B = A + rng.standard_normal((10000, game.d)) * 10 ** rng.uniform(-3, 1, (10000, 1))
        worst_ratio, worst_slack = 0.0, np.inf
        for s, s2 in zip(A[:3000], B[:3000]):
            dP = round_stacked(game, s, alpha, tau) - round_stacked(game, s2, alpha, tau)
            dS, dF = s - s2, game.F(s) - game.F(s2)
            lhs, base = dP @ Sinv @ dP, dS @ Sinv @ dS
            worst_ratio = max(worst_ratio, np.sqrt(lhs / base))
            # inequality (7): lhs <= base - alpha (2 - alpha tau ell) <dS, dF>; slack relative to base
            worst_slack = min(worst_slack, (base - alpha * (2 - alpha * tau * ell) * (dS @ dF) - lhs) / base)
        rows.append({"tau": tau, "alpha_tau_ell": c_step, "max_norm_ratio": worst_ratio,
                     "min_slack_ineq7": worst_slack})
inside = [r for r in rows if "skipped" not in r and r["alpha_tau_ell"] <= 2.0]
report["checks"]["C3_property2"] = {"rows": rows,
                                    "pass": bool(max(r["max_norm_ratio"] for r in inside) <= 1 + 1e-10
                                                 and min(r["min_slack_ineq7"] for r in inside) >= -1e-10)}
print("C3  Property 2, max weighted-norm ratio for alpha*tau*ell <= 2: %.6f ; min slack in (7): %.2e"
      % (max(r["max_norm_ratio"] for r in inside), min(r["min_slack_ineq7"] for r in inside)))
for r in rows:
    if "skipped" not in r and r["alpha_tau_ell"] > 2:
        print("    outside the proposition (alpha*tau*ell = 3), tau=%d: max ratio %.4f" % (r["tau"], r["max_norm_ratio"]))

# ---- C4: Property 3 -----------------------------------------------------------------
rows = []
for tau in TAUS:
    for label, alpha in [("alpha*tau*ell=1", 1 / (tau * ell)), ("alpha*tau*L_max=1", 1 / (tau * Lmax))]:
        lo, hi = np.inf, 0.0
        for _ in range(2000):
            s = 3 * rng.standard_normal(game.d)
            q = np.linalg.norm(s - round_stacked(game, s, alpha, tau)) / (alpha * tau * np.linalg.norm(game.F(s)))
            lo, hi = min(lo, q), max(hi, q)
        rows.append({"tau": tau, "step": label, "min_ratio": lo, "max_ratio": hi})
report["checks"]["C4_property3"] = {"rows": rows,
                                    "pass": bool(min(r["min_ratio"] for r in rows) >= 0.5 - 1e-12
                                                 and max(r["max_ratio"] for r in rows) <= 1 + 1e-12)}
print("C4  Property 3, ||s-P(s)|| / (alpha tau ||F(s)||) in [%.4f, %.4f]  (must be within [0.5, 1])"
      % (min(r["min_ratio"] for r in rows), max(r["max_ratio"] for r in rows)))

# ---- C5, C6: Theorems A and B -------------------------------------------------------
R_LIST = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
rows = []
for seed in range(5):
    g = random_b1_game(np.random.default_rng(1000 + seed), coupling=[0.3, 1.0, 3.0, 1.0, 1.0][seed])
    ell_g = g.constants()["ell"]
    s0 = 3 * np.random.default_rng(2000 + seed).standard_normal(g.d)
    xs = g.nearest_equilibrium(s0)
    e0sq = float((s0 - xs) @ (s0 - xs))
    for tau in [1, 5, 20]:
        for c_step in [0.5, 1.0]:
            alpha = c_step / (tau * ell_g)
            Sinv = np.linalg.inv(S_tau(g, alpha, tau))
            E0 = float((s0 - xs) @ Sinv @ (s0 - xs))
            c = alpha * (2 - alpha * tau * ell_g) / ell_g
            pearl = run_pearl(g, s0, alpha, tau, max(R_LIST), checkpoints=R_LIST)
            for R in R_LIST:
                vA = sq_residual(g, pearl[R])
                vB = sq_residual(g, run_alg2(g, s0, alpha, tau, R))
                rows.append({"seed": seed, "tau": tau, "alpha_tau_ell": c_step, "R": R,
                             "A_over_sharp_bound": vA / (2 * E0 / (c * (R + 1))),
                             "A_over_plain_bound": vA / (4 * ell_g * e0sq / (alpha * tau * (R + 1))),
                             "B_over_sharp_bound": vB / (8 * E0 / (alpha**2 * tau * (R + 1) ** 2)),
                             "B_over_plain_bound": vB / (16 * e0sq / (alpha * tau * (R + 1)) ** 2)})
mx = {k: max(r[k] for r in rows) for k in rows[0] if "bound" in k}
report["checks"]["C5_C6_theorems"] = {"max_value_over_bound": mx, "n_runs": len(rows),
                                      "pass": bool(max(mx.values()) <= 1.0)}
print("C5  Theorem A, max (value / bound): sharp %.3f, plain %.3f" % (mx["A_over_sharp_bound"], mx["A_over_plain_bound"]))
print("C6  Theorem B, max (value / bound): sharp %.3f, plain %.3f" % (mx["B_over_sharp_bound"], mx["B_over_plain_bound"]))

report["all_pass"] = bool(all(c["pass"] for c in report["checks"].values()))
save_json("e0_checks.json", report)
print("\nALL PASS" if report["all_pass"] else "\nSOME CHECK FAILED")
assert report["all_pass"]
