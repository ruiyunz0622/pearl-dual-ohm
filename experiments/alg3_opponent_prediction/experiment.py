"""Run the gates first, then scan all comparison games."""
import os
import sys
from importlib.metadata import version
import platform
from core import games, save, G3_SEED, G4_SEED, TARGET, LIMIT, DIVERGENCE
from checks import implementation_checks, edge_check, validate, replay_winners
from sweep import jobs, run_jobs, write_runs, N_COARSE, N_BEST, N_EDGE


def main():
    instances = list(games())
    checks = implementation_checks(instances)
    print("Checks 1, 2 and 4 passed. Checking the G1 stability boundaries.", flush=True)
    g1 = run_jobs(jobs(instances[:1]))
    checks["G1_edges"] = edge_check(g1)
    validate(g1)
    save("checks.json", checks)
    print("All four checks passed.", flush=True)
    if "--checks-only" in sys.argv:
        return
    save("environment.json", dict(python=sys.version, platform=platform.platform(),
        packages={p: version(p) for p in ("numpy", "matplotlib", "pillow", "ipykernel",
                                          "nbformat", "nbclient", "nbconvert")},
        threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                 "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        workers=int(os.environ.get("EXPERIMENT_WORKERS", "4"))))
    save("design.json", dict(target=TARGET, divergence=DIVERGENCE, limit=LIMIT,
        coarse=N_COARSE, best_refinement=N_BEST, edge_refinement=N_EDGE,
        G3_seed=G3_SEED, G4_seed=G4_SEED,
        instances=[dict(game=g, b=b, s0=x, H=game.H, dims=game.dims, a=game.a)
                   for g, b, game, x in instances]))
    results = g1
    write_runs(g1)
    for group in ("G2", "G3", "G4"):
        batch = jobs([item for item in instances if item[0] == group])
        print(f"{group}: scanning {len(batch)} method and budget combinations.", flush=True)
        current = run_jobs(batch)
        validate(current)
        write_runs(current)
        results.extend(current)
    print("Replaying all winning strides with literal local steps.", flush=True)
    save("replay.json", replay_winners(instances, results))
    save("summary.json", [s for s, _ in results])
    print(f"Verified {len(results)} configurations and {sum(len(r) for _,r in results)} trials.")


if __name__ == "__main__":
    main()
