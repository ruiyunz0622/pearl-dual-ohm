"""Shared code for the Algorithm 2 numerical experiments (deterministic case).

Notation follows docs `round-operator-lemma.md` and `lower-bound-example.md`:

    F(x) = H x + a          joint operator of an affine game (each player's own-variable gradient, stacked)
    D                       block-diagonal part of H (the A_i of assumption B1)
    s_p                     synchronization point at the start of round p
    P(s)                    round operator: tau local gradient steps per player, opponents frozen at s
    alpha, tau              local step size, local steps per round
    ell                     pairwise cocoercivity constant of F (assumption B2)
    e0                      distance from the starting point to an equilibrium (assumption B3)

Every algorithm is implemented by iterating its definition. The closed form of
Lemma 1, P(s) = s - alpha * S_tau * F(s), is implemented separately and is used
only as an object to be checked (experiment E0), never to produce results.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# Games
# ----------------------------------------------------------------------------
class AffineGame:
    """n-player game whose joint operator is affine: F(x) = H x + a.

    Player i owns the coordinates `slices[i]`. Its own-variable gradient is
        grad_i(y^i; x^{-i}) = A_i y^i + sum_{j != i} H_ij x^j + a_i ,
    where A_i = H_ii must be symmetric (assumption B1, self-quadratic cost).
    """

    def __init__(self, H, a, dims, name=""):
        self.H = np.asarray(H, dtype=float)
        self.a = np.asarray(a, dtype=float)
        self.dims = list(dims)
        self.d = int(sum(dims))
        assert self.H.shape == (self.d, self.d) and self.a.shape == (self.d,)
        edges = np.concatenate([[0], np.cumsum(self.dims)])
        self.slices = [slice(int(edges[i]), int(edges[i + 1])) for i in range(len(dims))]
        self.D = np.zeros_like(self.H)
        for sl in self.slices:
            self.D[sl, sl] = self.H[sl, sl]
        self.O = self.H - self.D          # coupling part: other players' influence
        self.name = name

    # -- operator -------------------------------------------------------------
    def F(self, x):
        return self.H @ x + self.a

    def grad_own(self, i, yi, s):
        """Gradient of f_i in its own variable at y^i, opponents frozen at s^{-i}."""
        sl = self.slices[i]
        return self.H[sl, sl] @ yi + self.O[sl, :] @ s + self.a[sl]

    # -- constants ------------------------------------------------------------
    def constants(self):
        """Exact constants of the game. See REPORT.md, section 'exact ell'."""
        H, D = self.H, self.D
        S = 0.5 * (H + H.T)               # symmetric part
        K = 0.5 * (H - H.T)               # antisymmetric part
        evS = np.linalg.eigvalsh(S)
        out = {
            "mu": float(evS[0]),                               # strong monotonicity constant (0 if none)
            "L": float(np.linalg.norm(H, 2)),                  # Lipschitz constant of F
            "L_max": float(np.linalg.eigvalsh(D)[-1]),         # largest own-curvature
            "b1_own_blocks_symmetric": bool(np.allclose(D, D.T)),
            "b1_own_blocks_psd": bool(np.linalg.eigvalsh(D)[0] >= -1e-12),
        }
        if np.abs(K).max() < 1e-14:        # H symmetric PSD: ell = lambda_max(H)
            assert evS[0] >= -1e-10, "symmetric H must be PSD for cocoercivity"
            out["ell"] = float(evS[-1])
        else:                              # S positive definite: ell = lambda_max(S + K^T S^{-1} K)
            assert evS[0] > 0, "need a positive definite symmetric part"
            M = S + K.T @ np.linalg.solve(S, K)
            out["ell"] = float(np.linalg.eigvalsh(0.5 * (M + M.T))[-1])
        return out

    def nearest_equilibrium(self, s0):
        """Equilibrium closest to s0 (the unique one when H is invertible)."""
        return s0 - np.linalg.pinv(self.H) @ self.F(s0)


def rotation_game(a, b):
    """Two players, one real variable each: f1 = a/2 u^2 + b u v, f2 = a/2 v^2 - b u v."""
    H = np.array([[a, b], [-b, a]], dtype=float)
    return AffineGame(H, np.zeros(2), [1, 1], name=f"rotation(a={a:g},b={b:g})")


def rotation_game_from_t(t, ell=1.0):
    """Member of the rotation family with cocoercivity constant exactly `ell` and a/ell = t."""
    return rotation_game(t * ell, ell * np.sqrt(t * (1.0 - t)))


def _sym_with_spectrum(rng, d, lo, hi):
    """Symmetric d x d matrix, eigenvalues uniform in [lo, hi] with both endpoints forced."""
    ev = rng.uniform(lo, hi, d)
    ev[0], ev[-1] = lo, hi
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return (Q * ev) @ Q.T


def random_b1_game(rng, dims=(2, 3, 4), own=(0.2, 1.0), coupling=1.0):
    """Small random game for E0: non-scalar symmetric positive definite A_i, antisymmetric coupling."""
    d = sum(dims)
    edges = np.concatenate([[0], np.cumsum(dims)])
    H = np.zeros((d, d))
    for i, di in enumerate(dims):
        si = slice(edges[i], edges[i + 1])
        H[si, si] = _sym_with_spectrum(rng, di, *own)
        for j in range(i + 1, len(dims)):
            sj = slice(edges[j], edges[j + 1])
            B = coupling * rng.standard_normal((di, dims[j]))
            H[si, sj] = B
            H[sj, si] = -B.T
    return AffineGame(H, rng.standard_normal(d), dims, name="random-B1")


def pearl_quadratic_game(rng, n=5, d=10, M=100, mu_A=0.01, L_A=1.0, L_B=10.0):
    """The n-player quadratic game of the PEARL-SGD paper (Section 4.1, Appendix D.1).

    A_{i,m} symmetric with eigenvalues in [mu_A, L_A]; for i < j, B_{i,j,m} with eigenvalues
    in [0, L_B] and B_{j,i,m} = -B_{i,j,m}^T; linear terms standard normal. The deterministic
    game uses the averages over m = 1..M.
    """
    D_ = n * d
    H = np.zeros((D_, D_))
    for i in range(n):
        si = slice(i * d, (i + 1) * d)
        H[si, si] = np.mean([_sym_with_spectrum(rng, d, mu_A, L_A) for _ in range(M)], axis=0)
        for j in range(i + 1, n):
            sj = slice(j * d, (j + 1) * d)
            B = np.mean([_sym_with_spectrum(rng, d, 0.0, L_B) for _ in range(M)], axis=0)
            H[si, sj] = B
            H[sj, si] = -B.T
    a = rng.standard_normal((M, D_)).mean(axis=0)
    return AffineGame(H, a, [d] * n, name=f"pearl-quadratic(L_B={L_B:g})")


def finite_sum_cocoercive_game(rng, n_terms=200, d=200, r=199, n_players=4):
    """Experiment 2 of the Dual-OHM paper, read as a game.

    F(x) = (1/n) sum_i (q_i q_i^T x_{1:r}, 0), q_i uniform on the unit sphere of R^r.
    H is symmetric positive semidefinite with a nontrivial null space (r < d), so F is
    cocoercive and not strongly monotone. The d coordinates are split evenly among players.
    """
    q = rng.standard_normal((n_terms, r))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    H = np.zeros((d, d))
    H[:r, :r] = q.T @ q / n_terms
    assert d % n_players == 0
    return AffineGame(H, np.zeros(d), [d // n_players] * n_players, name="finite-sum-cocoercive")


# ----------------------------------------------------------------------------
# One round, three implementations
# ----------------------------------------------------------------------------
def round_players(game, s, alpha, tau, grad_own=None):
    """P(s), literal: each player takes tau gradient steps on its own cost, opponents frozen at s."""
    grad_own = grad_own or game.grad_own
    out = s.copy()
    for i, sl in enumerate(game.slices):
        yi = s[sl].copy()
        for _ in range(tau):
            yi = yi - alpha * grad_own(i, yi, s)
        out[sl] = yi
    return out


def round_stacked(game, s, alpha, tau):
    """P(s), the same tau local steps written for all players at once (used for speed).

    The opponents' contribution c = O s + a is computed once from s and stays frozen;
    each local step is y <- y - alpha * (D y + c). E0 checks this equals `round_players`.
    """
    c = game.O @ s + game.a
    D = game.D
    y = s.copy()
    for _ in range(tau):
        y = y - alpha * (D @ y + c)
    return y


def S_tau(game, alpha, tau):
    """S_tau = sum_{j=0}^{tau-1} (I - alpha D)^j."""
    I = np.eye(game.d)
    M = I - alpha * game.D
    S, P = np.zeros_like(I), I.copy()
    for _ in range(tau):
        S += P
        P = P @ M
    return S


def round_closed_form(game, s, alpha, tau, F=None):
    """Lemma 1: P(s) = s - alpha * S_tau * F(s). Only used as the object being checked."""
    Fs = game.F(s) if F is None else F(s)
    return s - alpha * S_tau(game, alpha, tau) @ Fs


# ----------------------------------------------------------------------------
# The two methods
# ----------------------------------------------------------------------------
def run_pearl(game, s0, alpha, tau, R, checkpoints=None, rnd=round_stacked):
    """Plain PEARL: s_{p+1} = P(s_p). Returns {R': s_{R'}} for R' in checkpoints (default: {R})."""
    checkpoints = {R} if checkpoints is None else set(checkpoints)
    s, out = s0.copy(), {}
    if 0 in checkpoints:
        out[0] = s.copy()
    for p in range(R):
        s = rnd(game, s, alpha, tau)
        if p + 1 in checkpoints:
            out[p + 1] = s.copy()
    return out


def run_alg2(game, s0, alpha, tau, R, rnd=round_stacked):
    """Algorithm 2 with horizon N = R + 1. Returns s_R.

        s_{p+1} = s_p + a_p [P(s_p) - P(s_{p-1})],  a_p = (N-p-1)/(N-p),  P(s_{-1}) := s_0,
    for p = 0..R-1. It evaluates P exactly R times (R communication rounds).
    """
    N = R + 1
    s, prev = s0.copy(), s0.copy()
    for p in range(R):
        out = rnd(game, s, alpha, tau)
        s = s + (N - p - 1) / (N - p) * (out - prev)
        prev = out
    return s


def sq_residual(game, s):
    Fs = game.F(s)
    return float(Fs @ Fs)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def save_json(name, obj):
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=1, default=default))
    return path


# Plot style: two series, fixed colors, plus marker/linestyle so identity is never color alone.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {
    "pearl": dict(color=BLUE, marker="o", ms=4.5, lw=1.8, label="PEARL"),
    "alg2": dict(color=ORANGE, marker="s", ms=4.5, lw=1.8, label="Algorithm 2"),
}


def style_axes(ax):
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
