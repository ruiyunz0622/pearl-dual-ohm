"""E1 and E2: the hand-computable two-player rotation game.

E1  For every budget R, the game G_R (a = ell/(R+1), b = ell sqrt(R)/(R+1)) of Theorem C.
    Checks Proposition 4 (exact PEARL formula), Theorem C (lower bound), Theorem A and B
    (upper bounds) and Corollary 2 (ratio), for tau in {1, 5, 20}.
E2  One fixed game (t = a/ell fixed), budget R swept. Locates the window of budgets in which
    Algorithm 2 is better, and compares it with the window the theory guarantees.

All plotted values are y = ||F(s_R)||^2 / (ell^2 e0^2), obtained by iterating the algorithms.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import (FIGURES, INK, MUTED, STYLE, rotation_game_from_t, run_alg2, run_pearl,
                  save_json, sq_residual, style_axes)

ELL, E0 = 1.0, 1.0
TAUS = [1, 5, 20]
S0_AXIS = np.array([1.0, 0.0])
_rng = np.random.default_rng(7)
_th = _rng.uniform(0, 2 * np.pi)
S0_RANDOM = np.array([np.cos(_th), np.sin(_th)])


# ---- closed forms (objects to be checked, not used to produce the plotted values) -------
def beta_of(t, alpha, tau):
    """Effective step of one round on the rotation game: beta = alpha sum_j (1 - alpha a)^j."""
    a = t * ELL
    return alpha * sum((1 - alpha * a) ** j for j in range(tau))


def pearl_exact(t, alpha, tau, R):
    """Proposition 4: y = t rho^R with rho = 1 - beta a (2 - beta ell)."""
    a, beta = t * ELL, beta_of(t, alpha, tau)
    rho = 1 - beta * a * (2 - beta * ELL)
    return t * rho ** np.asarray(R, dtype=float)


def alg2_exact(t, alpha, tau, R):
    """Algorithm 2 on the rotation game: y = |1 - z^N|^2 / (beta ell N)^2, z = 1 - beta (a - i b).

    Follows from the terminal formula s_R = (1/N) sum_{k<N} M^k s_0 for Dual-OHM on a linear map
    (no-linear-bound note, Part B) with M = I - beta H, and H acting as multiplication by a - i b.
    """
    a, b, beta = t * ELL, ELL * np.sqrt(t * (1 - t)), beta_of(t, alpha, tau)
    z = 1 - beta * (a - 1j * b)
    N = np.asarray(R, dtype=float) + 1
    return np.abs(1 - z ** N) ** 2 / (beta * ELL * N) ** 2


def y_of(game, s):
    return sq_residual(game, s) / (ELL * E0) ** 2


def log_int_grid(lo, hi, n):
    return sorted(set(int(round(v)) for v in np.logspace(np.log10(lo), np.log10(hi), n)))


# =============================================================================
# E1
# =============================================================================
R_GRID = log_int_grid(1, 10000, 45)
e1 = {"R": R_GRID, "taus": TAUS, "runs": {}}
max_err_pearl = max_err_alg2 = max_start_diff = 0.0
for tau in TAUS:
    alpha = 1 / (tau * ELL)
    rec = {k: [] for k in ["pearl", "pearl_half_step", "alg2", "pearl_exact", "alg2_exact"]}
    for R in R_GRID:
        t = 1 / (R + 1)
        g = rotation_game_from_t(t, ELL)
        yp = y_of(g, run_pearl(g, S0_AXIS, alpha, tau, R)[R])
        yh = y_of(g, run_pearl(g, S0_AXIS, alpha / 2, tau, R)[R])
        y2 = y_of(g, run_alg2(g, S0_AXIS, alpha, tau, R))
        # the starting direction should not matter (Proposition 4, Step 3)
        yp_r = y_of(g, run_pearl(g, S0_RANDOM, alpha, tau, R)[R])
        y2_r = y_of(g, run_alg2(g, S0_RANDOM, alpha, tau, R))
        max_start_diff = max(max_start_diff, abs(yp_r / yp - 1), abs(y2_r / y2 - 1))
        ype, y2e = float(pearl_exact(t, alpha, tau, R)), float(alg2_exact(t, alpha, tau, R))
        max_err_pearl = max(max_err_pearl, abs(yp / ype - 1),
                            abs(yh / float(pearl_exact(t, alpha / 2, tau, R)) - 1))
        max_err_alg2 = max(max_err_alg2, abs(y2 / y2e - 1))
        for k, v in zip(rec, [yp, yh, y2, ype, y2e]):
            rec[k].append(v)
    e1["runs"][str(tau)] = rec

# bounds, as pure numbers in the normalized units
Rv = np.array(R_GRID, dtype=float)
thmA = 4 / (Rv + 1)                                   # Theorem A at alpha tau = 1/ell
thmC = (1 / (Rv + 1)) * (Rv / (Rv + 1)) ** Rv         # Theorem C, first form (>= 1/(e (R+1)))
checks = {"prop4_max_rel_err_pearl": max_err_pearl, "alg2_closed_form_max_rel_err": max_err_alg2,
          "start_direction_max_rel_diff": max_start_diff, "per_tau": {}}
for tau in TAUS:
    rec = {k: np.array(v) for k, v in e1["runs"][str(tau)].items()}
    cB = 4.0 if tau == 1 else 16.0
    thmB = cB / (Rv + 1) ** 2
    ratio = rec["alg2"] / rec["pearl"]
    checks["per_tau"][str(tau)] = {
        "pearl_times_Rp1_min": float((rec["pearl"] * (Rv + 1)).min()),
        "pearl_times_Rp1_max": float((rec["pearl"] * (Rv + 1)).max()),
        "pearl_times_Rp1_at_Rmax": float(rec["pearl"][-1] * (Rv[-1] + 1)),
        "pearl_half_step_times_Rp1_at_Rmax": float(rec["pearl_half_step"][-1] * (Rv[-1] + 1)),
        "thmC_lower_bound_holds": bool(np.all(rec["pearl"] >= thmC * (1 - 1e-9))
                                       and np.all(rec["pearl_half_step"] >= thmC * (1 - 1e-9))),
        "thmA_upper_bound_holds": bool(np.all(rec["pearl"] <= thmA)),
        "alg2_times_Rp1sq_max": float((rec["alg2"] * (Rv + 1) ** 2).max()),
        "thmB_upper_bound_holds": bool(np.all(rec["alg2"] <= thmB * (1 + 1e-12))),
        "cor2_ratio_bound_holds": bool(np.all(ratio <= cB * np.e / (Rv + 1) * (1 + 1e-9))),
    }
    # exhaustive scan of small budgets: where is Algorithm 2 not yet better on G_R?
    alpha = 1 / (tau * ELL)
    worse = []
    for R in range(1, 201):
        g = rotation_game_from_t(1 / (R + 1), ELL)
        if y_of(g, run_alg2(g, S0_AXIS, alpha, tau, R)) >= y_of(g, run_pearl(g, S0_AXIS, alpha, tau, R)[R]):
            worse.append(R)
    checks["per_tau"][str(tau)]["budgets_1_to_200_where_alg2_not_better"] = worse
e1["checks"] = checks
e1["table_R"] = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
tab = []
for R in e1["table_R"]:
    row = {"R": R}
    for tau in TAUS:
        alpha = 1 / (tau * ELL)
        g = rotation_game_from_t(1 / (R + 1), ELL)
        yp = y_of(g, run_pearl(g, S0_AXIS, alpha, tau, R)[R])
        y2 = y_of(g, run_alg2(g, S0_AXIS, alpha, tau, R))
        row[f"tau{tau}"] = {"pearl_x_Rp1": yp * (R + 1), "alg2_x_Rp1sq": y2 * (R + 1) ** 2, "pearl_over_alg2": yp / y2}
    tab.append(row)
e1["table"] = tab
save_json("e1_rotation_family.json", e1)

print("E1 checks")
print("  Prop. 4, max rel. err (PEARL simulated vs exact):      %.1e" % max_err_pearl)
print("  Alg. 2 closed form, max rel. err (simulated vs exact): %.1e" % max_err_alg2)
print("  starting direction, max rel. difference:               %.1e" % max_start_diff)
for tau in TAUS:
    c = checks["per_tau"][str(tau)]
    print(f"  tau={tau:2d}: PEARL*(R+1) in [{c['pearl_times_Rp1_min']:.4f}, {c['pearl_times_Rp1_max']:.4f}], "
          f"at R=1e4 {c['pearl_times_Rp1_at_Rmax']:.4f} (half step {c['pearl_half_step_times_Rp1_at_Rmax']:.4f}); "
          f"max Alg2*(R+1)^2 = {c['alg2_times_Rp1sq_max']:.4f}; bounds A/B/C/Cor2 hold: "
          f"{c['thmA_upper_bound_holds']}/{c['thmB_upper_bound_holds']}/{c['thmC_lower_bound_holds']}/{c['cor2_ratio_bound_holds']}; "
          f"Alg2 not better at R in {c['budgets_1_to_200_where_alg2_not_better']}")
print("  table (tau=1, 5, 20): R | PEARL*(R+1) | Alg2*(R+1)^2 | PEARL/Alg2")
for row in tab:
    print("   %6d " % row["R"] + " | ".join("%.4f %7.4f %9.2f" % (row[f"tau{t}"]["pearl_x_Rp1"],
          row[f"tau{t}"]["alg2_x_Rp1sq"], row[f"tau{t}"]["pearl_over_alg2"]) for t in TAUS))

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
for ax, tau in zip(axes, TAUS):
    rec = e1["runs"][str(tau)]
    cB = 4 if tau == 1 else 16
    ax.loglog(Rv, thmA, color=MUTED, lw=1, ls="--", label="Thm A (PEARL upper): 4/(R+1)")
    ax.loglog(Rv, 1 / (np.e * (Rv + 1)), color=MUTED, lw=1, ls=":", label="Thm C (PEARL lower): 1/(e(R+1))")
    ax.loglog(Rv, cB / (Rv + 1) ** 2, color=MUTED, lw=1, ls="-.", label=f"Thm B (Alg. 2 upper): {cB}/(R+1)$^2$")
    ax.loglog(Rv, rec["pearl"], **STYLE["pearl"])
    ax.loglog(Rv, rec["alg2"], **STYLE["alg2"])
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.set_title(rf"$\tau$ = {tau}", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("communication rounds R  (each point is a different game $G_R$)")
    style_axes(ax)
axes[0].set_ylabel(r"$\|F(s_R)\|^2 / (\ell^2 e_0^2)$")
fig.suptitle("E1. Hardest game of the rotation family for each budget: PEARL decays like 1/R, Algorithm 2 like 1/R$^2$",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(FIGURES / "e1_rotation_family.png", dpi=170)
plt.close(fig)

# =============================================================================
# E2
# =============================================================================
T_LIST = [1e-2, 1e-3]
e2 = {"t": T_LIST, "taus": TAUS, "runs": {}, "windows": {}}
max_err2 = 0.0
for t in T_LIST:
    g = rotation_game_from_t(t, ELL)
    R_max = int(round(20 / t))
    grid = log_int_grid(1, R_max, 60)
    for tau in TAUS:
        alpha = 1 / (tau * ELL)
        cB = 4.0 if tau == 1 else 16.0
        traj = run_pearl(g, S0_AXIS, alpha, tau, R_max, checkpoints=grid)
        yp = [y_of(g, traj[R]) for R in grid]
        y2 = [y_of(g, run_alg2(g, S0_AXIS, alpha, tau, R)) for R in grid]
        max_err2 = max(max_err2, np.max(np.abs(np.array(yp) / pearl_exact(t, alpha, tau, grid) - 1)),
                       np.max(np.abs(np.array(y2) / alg2_exact(t, alpha, tau, grid) - 1)))
        e2["runs"][f"t={t:g},tau={tau}"] = {"R": grid, "pearl": yp, "alg2": y2}

        # windows over ALL integer budgets, located with the (just verified) closed forms ...
        allR = np.arange(1, 40 * int(1 / t) + 1)
        pe, a2 = pearl_exact(t, alpha, tau, allR), alg2_exact(t, alpha, tau, allR)
        guar = allR[cB / (allR + 1.0) ** 2 < pe]            # Theorem B bound below PEARL's exact value
        obs = allR[a2 < pe]                                 # Algorithm 2 actually below PEARL
        win = {"guaranteed": [int(guar[0]), int(guar[-1])] if guar.size else None,
               "guaranteed_is_contiguous": bool(guar.size and guar[-1] - guar[0] + 1 == guar.size),
               "observed": [int(obs[0]), int(obs[-1])],
               "observed_exceptions_inside": int(obs[-1] - obs[0] + 1 - obs.size),
               "alg2_x_Rp1sq_at_last_R": float(a2[-1] * (allR[-1] + 1.0) ** 2)}
        # ... and the observed end points confirmed by iterating the algorithms
        conf = {}
        for R in [obs[0] - 1, obs[0], obs[-1], obs[-1] + 1]:
            if R >= 1:
                conf[int(R)] = bool(y_of(g, run_alg2(g, S0_AXIS, alpha, tau, int(R)))
                                    < y_of(g, run_pearl(g, S0_AXIS, alpha, tau, int(R))[int(R)]))
        win["simulated_alg2_better_at"] = conf
        win["endpoints_confirmed_by_simulation"] = bool(
            conf.get(int(obs[0]), False) and conf.get(int(obs[-1]), False)
            and not conf.get(int(obs[0] - 1), False) and not conf.get(int(obs[-1] + 1), False))
        e2["windows"][f"t={t:g},tau={tau}"] = win
e2["closed_forms_max_rel_err"] = float(max_err2)
save_json("e2_fixed_game_window.json", e2)

print("\nE2 checks: closed forms vs simulation, max rel. err %.1e" % max_err2)
for k, w in e2["windows"].items():
    print(f"  {k:16s} guaranteed window {w['guaranteed']} | observed window {w['observed']} "
          f"(exceptions inside: {w['observed_exceptions_inside']}; end points confirmed: "
          f"{w['endpoints_confirmed_by_simulation']}) | Alg2*(R+1)^2 at last R: {w['alg2_x_Rp1sq_at_last_R']:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, t in zip(axes, T_LIST):
    run, win = e2["runs"][f"t={t:g},tau=1"], e2["windows"][f"t={t:g},tau=1"]
    R = np.array(run["R"], dtype=float)
    ax.axvspan(*win["guaranteed"], color="#efefef", lw=0,
               label=f"guaranteed by theory: R in [{win['guaranteed'][0]}, {win['guaranteed'][1]}]")
    for k, edge in enumerate(win["observed"]):
        ax.axvline(edge, color=MUTED, lw=1, ls=":",
                   label=f"observed: R in [{win['observed'][0]}, {win['observed'][1]}]" if k == 0 else None)
    ax.loglog(R, 4 / (R + 1) ** 2, color=MUTED, lw=1, ls="-.", label="Thm B (Alg. 2 upper): 4/(R+1)$^2$")
    ax.loglog(R, run["pearl"], **STYLE["pearl"])
    ax.loglog(R, run["alg2"], **STYLE["alg2"])
    ax.set_ylim(min(run["alg2"]) / 3000, 5 * t)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.set_title(rf"t = a/$\ell$ = {t:g}   ($\ell/\mu$ = {1/t:g}),  $\tau$ = 1", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("communication rounds R  (one fixed game)")
    style_axes(ax)
axes[0].set_ylabel(r"$\|F(s_R)\|^2 / (\ell^2 e_0^2)$")
fig.suptitle("E2. One fixed game: Algorithm 2 is better between the dotted lines; PEARL's linear rate wins afterwards",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(FIGURES / "e2_fixed_game_window.png", dpi=170)
plt.close(fig)
