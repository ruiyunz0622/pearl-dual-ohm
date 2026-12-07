"""Deterministic games and one-round implementations for Experiment A."""
from pathlib import Path
import sys
import json

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
METHODS = ("M0", "M1", "M2", "M3")
TAUS = (1, 5, 20)
COUPLINGS = (1, 3, 10, 30, 100)
LIMIT, TARGET, DIVERGENCE = 200_000, 1e-6, 1e6
G3_SEED = 767
G4_SEED = 0

# Load the reference implementation unchanged, independently of notebook imports.
sys.path.insert(0, str(HERE.parent))
from alg2_numerics import core as reference
sys.path.pop(0)


def save(name, value):
    RESULTS.mkdir(exist_ok=True)
    def encode(x):
        return x.tolist() if isinstance(x, np.ndarray) else x.item()
    (RESULTS / name).write_text(json.dumps(value, default=encode, allow_nan=False,
                                           indent=2) + "\n", encoding="utf-8")


def spread_game(rng):
    def orthogonal():
        q, r = np.linalg.qr(rng.standard_normal((10, 10)))
        return q * np.sign(np.diag(r))

    def own():
        q = orthogonal()
        return (q * np.geomspace(1., 100., 10)) @ q.T

    d1, d2 = own(), own()
    u, v = orthogonal(), orthogonal()
    cross = (u * np.geomspace(1., 10., 10)) @ v.T
    H = np.block([[d1, cross], [-cross.T, d2]])
    return reference.AffineGame(H, rng.standard_normal(20), [10, 10], name="spread")


def games():
    """One fixed start per instance. G4 uses the literal seed, without E3b's offset."""
    yield "G1", 1, reference.rotation_game(0., 1.), np.array([1., 0.])
    for b in COUPLINGS:
        yield "G2", b, reference.rotation_game(1., b), np.array([1., 0.])
    rng = np.random.default_rng(G3_SEED)
    game = spread_game(rng)
    yield "G3", None, game, rng.standard_normal(game.d)
    rng = np.random.default_rng(G4_SEED)
    game = reference.pearl_quadratic_game(rng, L_B=10.)
    yield "G4", None, game, rng.standard_normal(game.d)


def schedule(method, tau):
    if method == "M1":
        return np.arange(1, tau + 1) / tau
    return np.full(tau, {"M0": 0., "M2": 1., "M3": .8}[method])


def local_round(game, s, previous, alpha, tau, method):
    """Literal local steps, stacked across players. K has zero own blocks."""
    y = s.copy()
    for theta in schedule(method, tau):
        opponents = s + theta * (s - previous)
        c = game.O @ opponents + game.a
        y = y - alpha * (game.D @ y + c)
    return y


def player_round(game, s, previous, alpha, tau, method):
    """Independent per-block implementation for checking indexing and initial values."""
    out = s.copy()
    weights = schedule(method, tau)
    for i, sl in enumerate(game.slices):
        y = s[sl].copy()
        for theta in weights:
            y -= alpha * game.grad_own(i, y, s + theta * (s - previous))
        out[sl] = y
    return out


def round_map(game, alpha, tau, method):
    """Return the linear map on [s_p - x*, s_{p-1} - x*] for one full exchange."""
    I = np.eye(game.d)
    T = I - alpha * game.D
    A, B = I, np.zeros_like(I)
    for theta in schedule(method, tau):
        A = T @ A - alpha * (1 + theta) * game.O
        B = T @ B + alpha * theta * game.O
    return np.block([[A, B], [I, np.zeros_like(I)]])


def radius(matrix):
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def bounds(game):
    L = float(np.linalg.norm(game.H, 2))
    own = float(np.linalg.eigvalsh(game.D)[-1])
    return L, own


def trajectory(matrix, H, error0, initial_squared):
    """Evaluate every integer round in blocks, stopping at the first crossing.

    The first block contains state 0. Applying M**n to a block of n consecutive
    states yields the next n states. Double n up to 1024, then reuse M**1024.
    All residuals are measured on the current block of the centered state.
    """
    states = np.concatenate([error0, error0])[:, None]
    power = matrix
    ratios = np.empty(LIMIT + 1)
    ratios[0] = 1.
    done = 0
    while done < LIMIT:
        width = states.shape[1]
        count = min(width, LIMIT - done)
        nxt = power @ states[:, :count]
        residuals = H @ nxt[:H.shape[0]]
        # Normalize before taking the square root. This preserves exact
        # boundary cases such as ratio 10**6 at p=6 for b=10 and alpha=1.
        r = np.sqrt(np.einsum("ij,ij->j", residuals, residuals) / initial_squared)
        hits = np.flatnonzero((r <= TARGET) | (r > DIVERGENCE) | ~np.isfinite(r))
        ratios[done + 1:done + count + 1] = r
        if hits.size:
            done += int(hits[0]) + 1
            if not np.isfinite(ratios[done]):
                raise FloatingPointError("Nonfinite residual before the divergence threshold")
            status = "reached" if ratios[done] <= TARGET else "diverged"
            break
        done += count
        if width < 1024:
            states = np.concatenate([states, nxt], axis=1)
            power = power @ power
        else:
            states = nxt
    else:
        status = "not reached"
    start = done - (done + 4) // 5
    factor = (ratios[done] / ratios[start]) ** (1 / (done - start))
    return dict(status=status, stop_round=done, relative_residual=ratios[done],
                tail_start=start, tail_relative_residual=ratios[start], contraction=factor)
