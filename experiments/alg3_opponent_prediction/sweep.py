"""Two-stage stride searches. Each trial evaluates the full sampled trajectory."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from core import METHODS, TAUS, RESULTS, bounds, radius, round_map, trajectory

N_COARSE, N_BEST, N_EDGE = 60, 12, 10


def search(job, *, relaxed=False):
    label, b, game, s0, method, tau = job
    L, own = bounds(game)
    if relaxed and label != "G3":
        raise ValueError("The relaxed local-step range is specific to G3")
    step_max = np.nextafter(2 / own, 0.) if relaxed else (1 / own if own else None)
    cap = tau * step_max if relaxed else (tau / own if own else 2 / abs(b))
    initial = game.F(s0)
    initial_squared = initial @ initial
    error0 = s0 - np.linalg.solve(game.H, -game.a)
    trials = {}

    def evaluate(h, stage):
        h = float(h)
        if h not in trials:
            alpha = min(h / tau, step_max) if own else h / tau
            M = round_map(game, alpha, tau, method)
            rho = radius(M)
            record = trajectory(M, game.H, error0, initial_squared)
            # At b=1, (1-alpha)**tau may be too small to move a float64
            # eigenvalue off one. For PEARL the exact test is 0 < q < 2/(1+b²).
            stable = rho < 1.
            if label == "G2" and method == "M0":
                stable = (1 - alpha)**tau > (b*b - 1) / (b*b + 1)
            trials[h] = dict(stride=h, alpha=alpha, stage=stage, rho=rho,
                             stable=stable, **record)
        return trials[h]

    grid = np.geomspace(1e-4 / L, cap, N_COARSE)
    coarse = [evaluate(h, "coarse") for h in grid]
    # If no target is reached, still search near the smallest spectral radius.
    def rank(row):
        if row["status"] == "reached":
            return (0, row["stop_round"], row["stride"])
        return (1, row["rho"], row["stride"])

    i = min(range(N_COARSE), key=lambda k: rank(coarse[k]))
    left, right = grid[max(i-1, 0)], grid[min(i+1, N_COARSE-1)]
    for h in np.geomspace(left, right, N_BEST + 2)[1:-1]:
        evaluate(h, "best")

    stable = [h for h in trials if trials[h]["stable"]]
    if stable and max(stable) < cap:
        lo = max(stable)
        hi = min(h for h in trials if h > lo)
        for _ in range(N_EDGE):
            mid = np.sqrt(lo * hi)
            if evaluate(mid, "edge")["stable"]:
                lo = mid
            else:
                hi = mid
    else:
        # A search boundary replaces a missing interior stability transition.
        interval = grid[-2:] if stable else grid[:2]
        for h in np.geomspace(*interval, N_EDGE + 2)[1:-1]:
            evaluate(h, "edge")

    ordered = [trials[h] for h in sorted(trials)]
    stable = [r["stride"] for r in ordered if r["stable"]]
    largest = max(stable, default=None)
    upper = next((r["stride"] for r in ordered if largest is None or r["stride"] > largest), None)
    best = min((r for r in ordered if r["status"] == "reached"), key=rank, default=None)
    rounds = best["stop_round"] if best else None
    summary = dict(game=label, b=b, method=method, tau=tau, L=L, L_max=own,
                   min_stride=grid[0], cap=cap, stable_stride=largest,
                   edge_upper=upper, cap_limited=largest == cap, rounds=rounds,
                   best_stride=best["stride"] if best else None,
                   contraction=best["contraction"] if best else None,
                   local_steps=tau * rounds if best else None,
                   ties=sum(r["stop_round"] == rounds and r["status"] == "reached"
                            for r in ordered),
                   counts={s: sum(r["status"] == s for r in ordered)
                           for s in ("reached", "not reached", "diverged")})
    return summary, ordered


def jobs(instances):
    return [(g, b, game, s0, m, tau) for g, b, game, s0 in instances
            for tau in TAUS for m in METHODS]


def run_jobs(batch):
    workers = int(os.environ.get("EXPERIMENT_WORKERS", "4"))
    if workers == 1:
        return list(map(search, batch))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(search, batch))


def write_runs(results, *, suffix=""):
    """Keep the twelve configurations for a given instance in a single file."""
    batches = {}
    for summary, rows in results:
        key = summary["game"]
        if key == "G2":
            key += f'_b{summary["b"]}'
        batches.setdefault(key, []).append(dict(summary=summary, trials=rows))
    for name, batch in batches.items():
        # One line per trial keeps the individual stride records easy to diff.
        def encode(row):
            return json.dumps(row, allow_nan=False, default=lambda v: v.item())
        chunks = []
        for item in batch:
            trials = ",\n    ".join(map(encode, item["trials"]))
            chunks.append('  {"summary": ' + encode(item["summary"]) +
                          ', "trials": [\n    ' + trials + '\n  ]}')
        text = "[\n" + ",\n".join(chunks) + "\n]\n"
        (RESULTS / (name + suffix + ".json")).write_text(text, encoding="utf-8")
