"""Compare the two per-step bounds on exactly the same seeded G3 instance."""
import json
import numpy as np

from core import (RESULTS, G3_SEED, METHODS, spread_game, save, round_map, bounds,
                  trajectory, radius)
from sweep import jobs, search, write_runs
from checks import validate, replay_winners, implementation_checks, require


def grid_check(game, start):
    """Probe a fixed band near the tau=1 winners without changing either primary grid."""
    _, own = bounds(game)
    e0 = start - np.linalg.solve(game.H, -game.a)
    f0 = game.F(start)
    probe = {}
    for method in METHODS:
        trials = []
        for k in range(1850, 2000):
            alpha = (k / 1000) / own
            matrix = round_map(game, alpha, 1, method)
            trial = trajectory(matrix, game.H, e0, f0 @ f0)
            trials.append(dict(alpha=alpha, alpha_Lmax=k / 1000, rho=radius(matrix), **trial))
        probe[method] = trials
    require(probe["M1"] == probe["M2"], "Ramp and endpoint probe mismatch")
    return probe


def main():
    rng = np.random.default_rng(G3_SEED)
    game = spread_game(rng)
    start = rng.standard_normal(game.d)
    instances = [("G3", None, game, start)]
    inputs = json.loads((RESULTS / "design.json").read_text())["instances"]
    saved = next(i for i in inputs if i["game"] == "G3")
    for key, value in (("H", game.H), ("a", game.a), ("s0", start)):
        np.testing.assert_allclose(value, saved[key], rtol=1e-12, atol=1e-12)
    checks = implementation_checks(instances)
    original = [search(j) for j in jobs(instances)]
    validate(original)
    baseline = json.loads((RESULTS / "G3.json").read_text())
    for (s, rows), old in zip(original, baseline, strict=True):
        for key in ("method", "tau", "rounds", "local_steps"):
            require(s[key] == old["summary"][key], f"Original G3 mismatch in {key}")
        np.testing.assert_allclose(s["best_stride"], old["summary"]["best_stride"], rtol=1e-12)
    checks["relaxed_implementation"] = implementation_checks(instances, relaxed=True)
    relaxed = [search(j, relaxed=True) for j in jobs(instances)]
    validate(relaxed, relaxed=True)
    checks["original_replay"] = replay_winners(instances, original)
    checks["relaxed_replay"] = replay_winners(instances, relaxed)
    pairs = []
    for (a, old_rows), (b, new_rows) in zip(original, relaxed, strict=True):
        # Using a common candidate pool separates changing the cap from moving the grid.
        hits = [r for r in old_rows + new_rows if r["status"] == "reached"]
        common = min(r["stop_round"] for r in hits if r["alpha"] <= 1 / a["L_max"])
        expanded = min(r["stop_round"] for r in hits)
        pairs.append(dict(original=a, relaxed=b, pooled_original_rounds=common,
                          pooled_relaxed_rounds=expanded))
    save("g3_tau1_probe.json", grid_check(game, start))
    write_runs(relaxed, suffix="_relaxed")
    save("g3_caps.json", dict(seed=G3_SEED, checks=checks, comparisons=pairs))
    print("G3   tau  rounds (old/new)    steps (old/new)   best relaxed stride   alpha*L_max")
    for row in pairs:
        a, b = row["original"], row["relaxed"]
        print(f'{b["method"]:4} {b["tau"]:3}  {a["rounds"]:5}/{b["rounds"]:<5}'
              f'       {a["local_steps"]:5}/{b["local_steps"]:<5}'
              f'           {b["best_stride"]:.8f}       {b["best_stride"]*b["L_max"]/b["tau"]:.6f}')


if __name__ == "__main__":
    main()
