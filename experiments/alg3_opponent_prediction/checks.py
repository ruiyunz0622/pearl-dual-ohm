"""Mandatory checks. Any failed check stops the driver before results are published."""
import numpy as np

from core import (METHODS, TAUS, bounds, local_round, player_round, reference,
                  round_map, LIMIT, TARGET, DIVERGENCE)


def require(test, message):
    if not test:
        raise AssertionError(message)


def implementation_checks(instances, *, relaxed=False):
    rng = np.random.default_rng(20261207)
    n0 = n1 = n_matrix = n_players = 0
    max_error = max_players = 0.
    for name, b, game, s0 in instances:
        L, own = bounds(game)
        root = np.linalg.solve(game.H, -game.a)
        for tau in TAUS:
            alpha = .05 / (L * tau)
            pearl = reference.run_pearl(game, s0, alpha, tau, 12, range(13))
            previous = s = s0.copy()
            for p in range(1, 13):
                previous, s = s, local_round(game, s, previous, alpha, tau, "M0")
                require(s.tobytes() == pearl[p].tobytes(), "M0 differs from PEARL")
                n0 += 1
            for method in METHODS:
                cap = tau / own if own else 2 / abs(b)
                if relaxed:
                    require(name == "G3", "Relaxed checks are G3 only")
                    cap = tau * np.nextafter(2 / own, 0.)
                for h in (1e-4 / L, .25 / L, cap):
                    M = round_map(game, h / tau, tau, method)
                    for _ in range(3):
                        x, z = rng.standard_normal((2, game.d))
                        literal = local_round(game, x, z, h / tau, tau, method)
                        by_player = player_round(game, x, z, h / tau, tau, method)
                        out = M @ np.concatenate([x - root, z - root])
                        actual = out[:game.d] + root
                        denom = max(np.linalg.norm(by_player), 1e-30)
                        max_error = max(max_error, np.linalg.norm(actual - by_player) / denom)
                        max_players = max(max_players, np.linalg.norm(literal - by_player) / denom)
                        n_matrix += 1
                        n_players += 1
        for h in (1e-4 / L, .05 / L, .5 / L):
            a = a_prev = s0.copy()
            z = z_prev = s0.copy()
            for _ in range(25):
                a_prev, a = a, local_round(game, a, a_prev, h, 1, "M1")
                z_prev, z = z, local_round(game, z, z_prev, h, 1, "M2")
                require(a.tobytes() == z.tobytes(), "M1 differs from M2 at tau=1")
                n1 += 1
    require(max_error < 1e-10 and max_players < 1e-10, "Round-map discrepancy")
    return dict(M0_vs_reference=dict(passed=True, byte_identical_points=n0),
                M1_vs_M2_tau1=dict(passed=True, byte_identical_points=n1),
                matrix_vs_players=dict(passed=True, comparisons=n_matrix,
                                       max_relative_error=max_error, tolerance=1e-10),
                stacked_vs_players=dict(passed=True, comparisons=n_players,
                                        max_relative_error=max_players))


def edge_check(g1):
    rows = []
    for s, trials in g1:
        tau, m = s["tau"], s["method"]
        if m == "M0":
            exact = 0.
            require(s["stable_stride"] is None, "Positive PEARL stride stable on G1")
        else:
            if m == "M1":
                exact = 2 * tau / ((tau + 1) * np.sqrt(2 * tau + 1))
            else:
                theta = {"M2": 1., "M3": .8}[m]
                exact = np.sqrt((2 * theta - 1) / ((2 * theta + 1) * theta**2))
            require(s["stable_stride"] < exact <= s["edge_upper"], "Missed G1 edge")
        require(all(row["stable"] == (row["stride"] < exact) for row in trials),
                "G1 stability label disagrees with formula")
        rows.append(dict(method=m, tau=tau, exact=exact, lower=s["stable_stride"],
                         upper=s["edge_upper"], error=exact - (s["stable_stride"] or 0.)))
    return dict(passed=True, cases=rows, max_absolute_error=max(r["error"] for r in rows))


def validate(results, *, relaxed=False):
    """Recompute the recorded metrics from the per-stride outcomes."""
    for s, rows in results:
        require(len(rows) == 82, "Unexpected grid size")
        if relaxed:
            require(s["game"] == "G3" and all(0 < r["alpha"] < 2 / s["L_max"]
                                                for r in rows), "Strict G3 step cap")
        else:
            require(all(r["alpha"] * s["L_max"] <= 1 + 1e-14 for r in rows), "Step cap")
        # Very near one, use the cancellation-free PEARL test in sweep.py.
        require(all(abs(r["rho"]-1) < 1e-12 or r["stable"] == (r["rho"] < 1)
                    for r in rows), "Spectral stability")
        if s["game"] == "G2" and s["method"] == "M0" and s["b"] == 10:
            require(rows[-1]["stop_round"] == 7, "Divergence threshold must be strict")
        hits = [(r["stop_round"], r["stride"]) for r in rows if r["status"] == "reached"]
        require(min(hits, default=(None, None)) == (s["rounds"], s["best_stride"]), "Best run")
        for r in rows:
            v = r["relative_residual"]
            expected = "reached" if v <= TARGET else "diverged" if v > DIVERGENCE else "not reached"
            require(expected == r["status"], "Threshold")
            require(expected != "not reached" or r["stop_round"] == LIMIT, "Premature stop")
    for i in range(0, len(results), 12):
        require(results[i+1][1] == results[i+2][1], "M1/M2 grids differ at tau=1")


def replay_winners(instances, results):
    """Independently replay each selected stride with literal, uncentered updates."""
    lookup = {(g, b): (game, x) for g, b, game, x in instances}
    verified, max_diff = 0, 0.
    for s, rows in results:
        if s["rounds"] is None:
            continue
        game, initial = lookup[s["game"], s["b"]]
        chosen = next(r for r in rows if r["stride"] == s["best_stride"])
        prev = x = initial.copy()
        norm0 = np.linalg.norm(game.F(x))
        for p in range(1, s["rounds"] + 1):
            prev, x = x, local_round(game, x, prev, chosen["alpha"], s["tau"], s["method"])
            r = np.linalg.norm(game.F(x)) / norm0
            if r <= TARGET or r > DIVERGENCE:
                break
        require(p == s["rounds"] and r <= TARGET, "First hit changed in literal replay")
        max_diff = max(max_diff, abs(r - chosen["relative_residual"]))
        verified += 1
    return dict(verified_first_hits=verified, max_absolute_relative_residual_difference=max_diff)
