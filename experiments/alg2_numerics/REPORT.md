# Numerical experiments for Algorithm 2: design, derivations, results, analysis

PEARL-Dual-OHM project, Algorithm 2, deterministic case · 2026-12-02

Companion theory notes: `round-operator-lemma.md` (the round operator, Theorems A and B) and `lower-bound-example.md` (the lower-bound example, Theorem C). The notation here is the same.

**Status.** This document reports numerical experiments. They check whether the pen-and-paper proofs hold on concrete instances, and they supply actual values where the theory is silent. They are not proofs. Every plotted value comes from running the algorithms round by round, not from a closed form.

## 0. Summary of results

| Experiment | Question | Outcome |
|:--|:--|:--|
| E0 | Do the pen-and-paper results hold for τ > 1? | All seven checks pass |
| E1 | Is there a game on which PEARL only achieves 1/R, and is Algorithm 2 at 1/R² on it? | Yes. For PEARL, y·(R+1) settles at 0.368 ≈ 1/e; for Algorithm 2, y·(R+1)² stays below 2.8 |
| E2 | On one fixed game, for which budgets R is Algorithm 2 better? | On an interval of budgets that widens with ℓ/μ; PEARL overtakes after it |
| E3b | What happens on the PEARL paper's own game? | It depends on ℓ/μ: at 13 PEARL wins quickly, at 1195 Algorithm 2 is better for R ≤ 5000, at 1.2×10⁵ Algorithm 2 is better throughout |
| E3c | What happens on the Dual-OHM paper's μ = 0 example? | Both upper bounds hold, but PEARL is better for every R |

Here y = ‖F(s_R)‖²/(ℓ²e₀²) is the normalized squared residual (defined in Section 1).

In one sentence: the advantage of Algorithm 2 is a worst-case advantage. On PEARL's hardest games (E1) the gap grows linearly in R; on a fixed game (E2, E3b) the advantage is confined to a range of budgets determined by ℓ/μ; on games that are not hard (E3c, and E3b with L_B = 1) PEARL is better. This agrees with the theory, and no experiment contradicts it.

## 1. Common setup

**Notation and results used (each label is followed by what it says).**

| Label | Content |
|:--|:--|
| F(x) | Joint operator: each player's gradient with respect to its own variable, stacked |
| s_p | Synchronization point at the start of round p; s_R is the output |
| 𝒫(s) | Round operator: each player takes τ local gradient steps with the opponents frozen at s |
| α, τ | Local step size, number of local steps per round |
| ℓ | Cocoercivity constant (the constant in B2); it caps the step size |
| μ | Strong monotonicity constant; μ = 0 means not strongly monotone |
| e₀ | Distance from the starting point to an equilibrium |
| B1 (self-quadratic) | Each player's cost is quadratic in its own variable: its gradient has the form A_i y^i + g_i(x^{-i}) with A_i symmetric positive semidefinite |
| B2 (pairwise cocoercivity) | ⟨F(x)−F(y), x−y⟩ ≥ (1/ℓ)‖F(x)−F(y)‖² for every pair of points |
| B3 (an equilibrium exists) | There is x* with F(x*) = 0 |
| Lemma 1 (exact formula for one round) | 𝒫(s) = s − αS_τF(s), where S_τ = Σ_{j<τ}(I−αD)^j and D is the block-diagonal matrix of the A_i |
| Property 2 (nonexpansiveness) | If ατℓ ≤ 2, 𝒫 does not move two points further apart in the S_τ⁻¹-weighted norm |
| Property 3 (conversion) | If ατL_max ≤ 1, (ατ/2)‖F(s)‖ ≤ ‖s−𝒫(s)‖ ≤ ατ‖F(s)‖ |
| Theorem A (upper bound for PEARL) | If ατℓ ≤ 1, ‖F(s_R)‖² ≤ 4ℓe₀²/(ατ(R+1)) |
| Theorem B (upper bound for Algorithm 2) | If ατℓ ≤ 1, ‖F(s_R)‖² ≤ 16e₀²/(ατ(R+1))²; the constant is 4 when τ = 1 |
| Proposition 4 (exact solution of PEARL on the rotation game) | ‖F(s_R)‖² = aℓρᴿe₀², with ρ = 1 − βa(2−βℓ) and β = αΣ_{j<τ}(1−αa)^j |
| Theorem C (lower bound) | On the game G_R (a = ℓ/(R+1)), PEARL has ‖F(s_R)‖² ≥ ℓ²e₀²/(e(R+1)) |
| Corollary 2 (ratio of the two methods) | On G_R, the squared residual of Algorithm 2 divided by that of PEARL is at most 16e/(R+1); 4e/(R+1) when τ = 1 |

**The two methods.**

- PEARL: s_{p+1} = 𝒫(s_p).
- Algorithm 2: N = R+1, s_{p+1} = s_p + a_p[𝒫(s_p) − 𝒫(s_{p−1})], a_p = (N−p−1)/(N−p), with the convention 𝒫(s_{−1}) := s_0. It evaluates 𝒫 exactly R times, that is, R communication rounds. The weights depend on N, so every budget R needs its own run.

**Rules shared by all experiments.**

1. Metric: y = ‖F(s_R)‖²/(ℓ²e₀²). In this unit, at step size ατ = 1/ℓ, Theorem A reads 4/(R+1), Theorem B reads 16/(R+1)² (4/(R+1)² when τ = 1) and Theorem C reads 1/(e(R+1)). All three are pure numbers.
2. Step size: both methods use the theoretical step ατ = 1/ℓ, with no tuning. ℓ is the exact value (derivation D1).
3. τ takes the values 1, 5 and 20.
4. Implementation: the algorithms are iterated round by round as defined. Closed forms appear only as objects to be checked.
5. Arithmetic is float64. Random seeds are fixed, so the results are exactly reproducible.

## 2. Derivations needed by the experiments

### D1. The exact ℓ of an affine game

**In plain words.** Our theorems and our step size depend on ℓ. The PEARL paper uses ℓ = L²/μ, which is only an upper bound. For a game with F(x) = Hx + a the smallest valid ℓ can be computed directly.

**Notation.** S = (H+Hᵀ)/2 is the symmetric part of H and K = (H−Hᵀ)/2 the antisymmetric part, so H = S + K.

**Proposition.** Let S be positive definite. The smallest constant for which B2 (pairwise cocoercivity) holds is

ℓ = λ_max(S + KᵀS⁻¹K).

If H itself is symmetric positive semidefinite (K = 0, S may be singular), then ℓ = λ_max(H).

**Proof.**

1. F(x) − F(y) = H(x−y). With z = x−y, B2 becomes: ⟨Hz, z⟩ ≥ (1/ℓ)‖Hz‖² for all z.
2. ⟨Hz, z⟩ = ⟨Sz, z⟩, because the antisymmetric part satisfies ⟨Kz, z⟩ = 0. So B2 is equivalent to HᵀH ⪯ ℓS.
3. For positive definite S, put X = HS^{-1/2}. The condition is XᵀX ⪯ ℓI, that is ℓ ≥ λ_max(XᵀX). XᵀX and XXᵀ have the same nonzero eigenvalues, so the smallest ℓ is λ_max(XXᵀ) = λ_max(HS⁻¹Hᵀ).
4. Expand: HS⁻¹Hᵀ = (S+K)S⁻¹(S−K) = S − K + K − KS⁻¹K = S − KS⁻¹K = S + KᵀS⁻¹K (using Kᵀ = −K).
5. For K = 0 the condition is H² ⪯ ℓH. In an eigenbasis of H this is λ_k² ≤ ℓλ_k, that is ℓ ≥ λ_max(H). ∎

**Check.** In the rotation game S = aI and K = bJ, and the formula gives a + b²/a = (a²+b²)/a, in agreement with Lemma 2 (the example satisfies the assumptions). Check C7 of E0 verifies the formula on a random game by direct search.

### D2. Simulating all players at once equals simulating them one by one

The per-player definition is: player i repeats y^i ← y^i − α[A_i y^i + Σ_{j≠i}H_ij s^j + a_i] τ times, with s unchanged during the whole round. Stacking this step over all players gives y ← y − α(Dy + c), where c = (H−D)s + a is computed once at the start of the round. The two are the same computation written differently. Neither uses the summation formula of Lemma 1. In the code `round_players` is the first and `round_stacked` the second; check C2 of E0 verifies that they agree. The later experiments use the second because it is faster.

### D3. Exact solution of Algorithm 2 on the rotation game (any τ)

**In plain words.** In the rotation game every direction has the same own-curvature a, so the τ local steps equal one step of an effective size β (first step of Proposition 4). Algorithm 2 is then Dual-OHM on the linear map M = I − βH, and for linear maps the terminal iterate has an exact formula.

**Derivation.**

1. One round: 𝒫(s) = s − βHs = Ms, with β = αΣ_{j<τ}(1−αa)^j.
2. Terminal iterate of Dual-OHM on a linear map (proved in Part B of `PEARL-Dual-OHM-no-linear-bound-derivation.md`): s_R = (1/N)Σ_{k=0}^{N−1} M^k s_0.
3. Identify (u, v) with the complex number w = u + iv. H acts as multiplication by h = a − ib, so M acts as multiplication by z = 1 − βh.
4. Sum the geometric series: s_R = (1 − z^N)/(N(1−z)) · s_0, and 1 − z = βh.
5. F(s_R) = h·s_R, hence ‖F(s_R)‖² = |1 − z^N|² e₀² / (βN)².

After normalization: y = |1 − z^N|²/(βℓN)², with z = 1 − β(a − ib).

For τ = 1 and α = 1/ℓ this reduces to the formula of the earlier notebook, (1/N²)[1 − 2ρ^N cos(Nθ) + ρ^{2N}]. Two consequences: since |z| < 1, |1 − z^N| ≤ 2, which matches the constant 4 of Theorem B; and on a fixed game, z^N → 0 as R grows, so y·(βℓ)²(R+1)² → 1.

The formula is compared with the round-by-round iteration in E1 and E2; the largest relative error is 4.8×10⁻¹¹.

### D4. The window of budgets guaranteed by the theory

Fix a rotation game with t = a/ℓ. PEARL's exact value is y = tρᴿ (Proposition 4). The upper bound for Algorithm 2 is C/(R+1)² (Theorem B), with C = 4 (τ = 1) or 16 (τ > 1). So whenever

C/(R+1)² < tρᴿ,

the theory guarantees that Algorithm 2 is better. The budgets R satisfying this inequality form the "guaranteed window". Its left end is where C/(R+1)² drops below t, roughly √(C/t). Its right end is where PEARL's geometric decay catches up with 1/R², of order (1/t)·ln(…). Both ends depend only on t, that is, only on ℓ/μ.

### D5. The n-player quadratic game of the PEARL paper satisfies B1-B3

The game: f_i = ½⟨x^i, A_i x^i⟩ + Σ_{j≠i}⟨x^i, B_ij x^j⟩ + ⟨a_i, x^i⟩, with A_i symmetric positive definite and B_ji = −B_ijᵀ (Appendix D.1 of the PEARL paper).

- B1: the gradient in the player's own variable is A_i x^i + (Σ_{j≠i}B_ij x^j + a_i), which is the form required by B1.
- B2: the diagonal blocks of H are the A_i and the off-diagonal blocks are the B_ij. Because B_ji = −B_ijᵀ, the coupling part is antisymmetric as a whole, so S = blockdiag(A_i) is positive definite, the formula of D1 applies, and ℓ = λ_max(S + KᵀS⁻¹K) is finite.
- B3: positive definite S implies that H is invertible, so x* = −H⁻¹a is the unique equilibrium.

For every seed the code checks that the A_i are symmetric positive semidefinite and computes ℓ by D1.

### D6. Experiment 2 of the Dual-OHM paper read as a game

The operator: F(x) = Hx, where the top-left r×r block of H is Q = (1/n)Σ_i q_i q_iᵀ and the rest is zero (d = 200, r = 199, n = 200, q_i uniform on the unit sphere).

- As a game: split the 200 coordinates evenly among 4 players, 50 each. Take the cost of player i to be f_i = ½⟨x^i, H_ii x^i⟩ + Σ_{j≠i}⟨x^i, H_ij x^j⟩; its gradient in x^i is exactly (Hx)^i.
- B1: H_ii is a principal block of the symmetric positive semidefinite matrix H, hence symmetric positive semidefinite.
- B2: H is symmetric positive semidefinite, and D1 gives ℓ = λ_max(H).
- B3: the solutions of Hx = 0 form the null space of H, which contains at least the last coordinate direction. The equilibrium is not unique. e₀ is taken as the distance from the starting point to the nearest equilibrium, that is, the distance from s_0 to the null space. Theorems A and B hold for any equilibrium; the nearest one gives the tightest bound.
- μ = 0: moving along the null space does not change F, so F is not strongly monotone and QSM (quasi-strong monotonicity) fails. The theorems of the PEARL paper do not apply here.

## 3. E0: checking the proofs numerically

**Question.** For τ > 1 the theory notes contain pen-and-paper proofs only. Do the statements hold numerically?

**Model.** A random 3-player game with dimensions 2, 3 and 4. The A_i are symmetric positive definite with eigenvalues in [0.2, 1] (deliberately not multiples of the identity, so that S_τ is not a scalar), and the coupling is antisymmetric. Constants of the instance: μ = 0.2, L = 4.29, L_max = 1, ℓ = 60.96.

**Design and results.** Each check computes the left side directly, the right side from the statement, and compares.

| Check | Statement checked | How | Result | Pass criterion |
|:--|:--|:--|:--|:--|
| C1 | Lemma 1 (exact formula for one round) | Simulate τ steps player by player and compare with s − αS_τF(s); τ ∈ {1,2,5,20}, 4 step sizes, 200 random points each | Largest relative error 3.1×10⁻¹⁴ | < 10⁻⁹ |
| C1′ | Lemma 1 when the opponents' influence is nonlinear | Replace the coupling by O·tanh(x) | 3.9×10⁻¹⁴ | < 10⁻⁹ |
| C2 | Derivation D2 (the two implementations agree) | As above, comparing the two implementations | 6.8×10⁻¹⁵ | < 10⁻⁹ |
| C3 | Property 2 (nonexpansiveness) and inequality (7) | ατℓ ∈ {1, 2}, 3000 random pairs each, ratio of weighted distances | Largest ratio 0.9983; smallest slack in (7) is +7.5×10⁻⁴ | Ratio ≤ 1, slack ≥ 0 |
| C4 | Property 3 (conversion) | 2000 random points, ‖s−𝒫(s)‖/(ατ‖F(s)‖) | Within [0.651, 1.000] | Within [0.5, 1] |
| C5 | Theorem A (upper bound for PEARL) | 5 games × 3 values of τ × 2 step sizes × 10 values of R | Largest value/bound 0.044 | ≤ 1 |
| C6 | Theorem B (upper bound for Algorithm 2) | As above | Largest value/bound 0.274 | ≤ 1 |
| C7 | Derivation D1 (exact ℓ) | ‖Hz‖²/⟨z,Hz⟩ over 200,000 random directions and at the extremal direction | Largest over random directions 57.16 ≤ 60.96; exactly 60.96 at the extremal direction | Never above the formula, and attained at the extremal direction |

**Additional observation.** C3 also tries the step ατℓ = 3, outside the range of the proposition: the ratio of weighted distances reaches 1.003, above 1. The step-size condition of Property 2 is therefore not superfluous.

**Reading.** All seven checks pass. One of the step sizes in C1 is α = 1.9/L_max, which satisfies no step-size condition, and the formula still holds exactly, in line with the statement that Lemma 1 needs no step-size condition. The ratios in C5 and C6 are far below 1: on ordinary random games both upper bounds are loose, as expected of worst-case bounds.

## 4. E1: the hardest rotation game for each budget

**Question.** Theorem A says PEARL is never slower than 1/R. Is there a game on which it really is that slow? On the same game, is Algorithm 2 at 1/R²? Do τ > 1 or a smaller step size change the picture?

**Model.** The two-player rotation game f₁ = (a/2)u² + buv, f₂ = (a/2)v² − buv. For each R take G_R: a = ℓ/(R+1), b = ℓ√R/(R+1), with ℓ = 1 and e₀ = 1. This is the same family as the example min_u max_v (μ/2)u² + uv − (μ/2)v² that Section 3.2 of the PEARL paper uses to illustrate player drift (a = μ, b = 1).

**Design.**

| Step | What is done | Purpose |
|:--|:--|:--|
| 1 | 45 log-spaced integer budgets R between 1 and 10⁴; build G_R for each and run both methods once, for τ ∈ {1,5,20} | Show the slopes of the two curves |
| 2 | Run PEARL again with half the step size | Check the claim in Theorem C that a smaller step does not help |
| 3 | Rerun from a starting point in a random direction | Check that the starting direction does not matter |
| 4 | Compare the simulated values with Proposition 4 and with the formula of D3 | Confirm that code and formulas agree |
| 5 | Compare the two methods at every R = 1…200 | Find the budget from which Algorithm 2 is better |

**Results.**

![E1](figures/e1_rotation_family.png)

Each point is a different game G_R.

| R | PEARL: y·(R+1), τ=1 | Algorithm 2: y·(R+1)², τ=1 | PEARL / Algorithm 2, τ=1 | PEARL / Algorithm 2, τ=20 |
|---:|---:|---:|---:|---:|
| 1 | 0.5000 | 1.250 | 0.80 | 0.76 |
| 5 | 0.4019 | 2.278 | 1.06 | 0.97 |
| 10 | 0.3855 | 2.504 | 1.69 | 1.54 |
| 100 | 0.3697 | 2.335 | 16.0 | 15.6 |
| 1000 | 0.3681 | 0.186 | 1978 | 2019 |
| 10000 | 0.3679 | 0.318 | 11579 | 11473 |

Checks:

- Largest relative error between simulation and Proposition 4 (exact solution of PEARL): 4.0×10⁻¹³; between simulation and D3 (exact solution of Algorithm 2): 2.6×10⁻¹¹; largest relative change when the starting direction is changed: 4.6×10⁻¹¹.
- For PEARL, y·(R+1) lies in [0.368, 0.52] for all three τ and settles at 0.3679 = 1/e for large R. It is always above the lower bound of Theorem C and below the upper bound 4 of Theorem A.
- With half the step size, y·(R+1) is 0.472 at R = 10⁴, larger than 0.368. A smaller step is slower, as Theorem C says.
- Largest value of y·(R+1)² for Algorithm 2: 2.58 (τ=1), 2.73 (τ=5), 2.77 (τ=20), all below the constants of Theorem B (4 and 16).
- The ratio bound of Corollary 2 holds at every point.
- Budgets at which Algorithm 2 is not better than PEARL: R = 1, 2, 3, 4 for τ = 1; R = 1, …, 5 for τ = 5 and 20. No exceptions afterwards up to R = 200.

**Reading.**

1. PEARL's 1/R is real. A tenfold increase of R reduces the squared residual only tenfold, with exactly the constant 1/e predicted by the theory.
2. On the same games Algorithm 2 decays like 1/R², the gap grows linearly in R, and at R = 10⁴ the two differ by four orders of magnitude.
3. Corollary 2 only guarantees that Algorithm 2 is better for R ≥ 43 (R ≥ 10 when τ = 1). In fact it is better from R = 5 or 6 on. The theoretical threshold is conservative.
4. τ hardly affects the results; the three panels are nearly identical. This matches the theory: the bounds depend on τ only through ατ.
5. The curve of Algorithm 2 oscillates. The reason is in D3: y contains |1 − z^N|², and the argument of z^N rotates with R. G_R is the hardest game for PEARL, not for Algorithm 2. For the comparison in which each method faces its own hardest game, see `bad_example_worst_case.ipynb`, where the worst case of Algorithm 2 approaches 4/(R+1)².

## 5. E2: one fixed game, and the budgets on which Algorithm 2 is better

**Question.** In E1 the game changes with R. If the game is fixed, for which R is Algorithm 2 better? Is this range determined by ℓ/μ?

**Model.** The same rotation game with t = a/ℓ fixed. Here μ = a, so ℓ/μ = 1/t. We take t = 10⁻² (ℓ/μ = 100) and t = 10⁻³ (ℓ/μ = 1000).

**Design.**

| Step | What is done | Purpose |
|:--|:--|:--|
| 1 | 60 log-spaced integer budgets R between 1 and 20/t; PEARL runs one trajectory, Algorithm 2 is rerun for every R | Draw the two curves |
| 2 | Compare the simulated values with Proposition 4 and D3 | Confirm that the formulas can be used |
| 3 | Find the "guaranteed window" over all integer R from the inequality of D4 | What the theory guarantees |
| 4 | Find the "observed window" over all integer R with the verified formulas, then confirm by simulating two budgets at each end | What actually happens |

Step 4 locates the end points with the formulas because simulating every integer R up to 40,000 is too slow. The four budgets at the end points are confirmed again by iteration.

**Results.**

![E2](figures/e2_fixed_game_window.png)

| t (ℓ/μ) | τ | Guaranteed window | Observed window | Exceptions inside | y·(R+1)² at the last R |
|:--|---:|:--|:--|---:|---:|
| 10⁻² (100) | 1 | [22, 710] | [5, 894] | 0 | 1.000 |
| 10⁻² (100) | 5 | [51, 504] | [5, 894] | 0 | 1.008 |
| 10⁻² (100) | 20 | [51, 505] | [5, 894] | 0 | 1.010 |
| 10⁻³ (1000) | 1 | [65, 10151] | [5, 11841] | 0 | 1.000 |
| 10⁻³ (1000) | 5 | [135, 8383] | [5, 11839] | 0 | 1.001 |
| 10⁻³ (1000) | 20 | [135, 8383] | [5, 11839] | 0 | 1.001 |

Largest relative error between formulas and simulation: 4.8×10⁻¹¹. All window end points are confirmed by simulation.

**Reading.**

1. Algorithm 2 is better on an interval of budgets and PEARL is better outside it. Beyond the right end, PEARL's linear convergence pulls away quickly.
2. The interval is determined by ℓ/μ: when ℓ/μ goes from 100 to 1000, the right end moves from 894 to about 11840, roughly 9 to 12 times ℓ/μ.
3. The observed window contains the guaranteed one and is wider. The theory guarantees a minimum.
4. The left end R = 5 must be read with care. In the figure the two curves nearly coincide for R below about 20, where Algorithm 2 is only marginally better. A visible advantage appears once R reaches a few multiples of √(ℓ/μ).
5. For τ > 1 the guaranteed window shrinks because the constant of Theorem B changes from 4 to 16. The observed window hardly changes. The factor 16 is lost in the change of norm in the proof and does not reflect the actual behaviour of the algorithm.
6. y·(R+1)² → 1 at the far end: on a fixed game and for large R, the squared residual of Algorithm 2 is about ℓ²e₀²/(R+1)², with constant 1, a quarter of the constant 4 in the upper bound. This confirms the consequence of D3, including for τ > 1.

## 6. E3b: the n-player quadratic game of the PEARL paper

**Question.** Does the picture persist on the original paper's own test game?

**Model.** The game of Section 4.1 of the PEARL paper, generated as in its Appendix D.1: n = 5 players, d = 10 dimensions each, averages over M = 100 terms; A_{i,m} with eigenvalues in [0.01, 1]; for i < j, B_{i,j,m} with eigenvalues in [0, L_B] and B_{j,i,m} = −B_{i,j,m}ᵀ. B1-B3 are verified in D5.

The difficulty is set by the coupling strength L_B, at three levels. L_B = 10 is the value of the original paper.

| L_B | μ | L | Exact ℓ | The paper's ℓ = L²/μ | ℓ/μ |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.442 | 1.68 | 5.78 | 6.42 | 13 |
| 10 | 0.442 | 15.97 | 527.6 | 577.7 | 1195 |
| 100 | 0.442 | 159.6 | 52707 | 57686 | 119365 |

(Medians over 10 seeds. The exact ℓ is about 9% smaller than L²/μ, so our step size is slightly larger than the one given by the paper's formula.)

**Design.** 10 seeds per level; a seed draws both the game and the starting point. R ∈ {10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000}. PEARL runs one trajectory; Algorithm 2 is rerun for every R. τ ∈ {1, 5, 20}. The figure shows the median and the range from minimum to maximum.

**Results (τ = 1, median of y).**

![E3b](figures/e3b_pearl_quadratic_game.png)

| R | L_B=1: PEARL | Algorithm 2 | L_B=10: PEARL | Algorithm 2 | L_B=100: PEARL | Algorithm 2 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.3e-2 | 1.1e-2 | 3.58e-4 | 3.57e-4 | 3.62e-6 | 3.62e-6 |
| 100 | 1.6e-6 | 9.8e-5 | 3.26e-4 | 1.64e-4 | 3.62e-6 | 3.59e-6 |
| 1000 | ~0 | 1.0e-6 | 1.26e-4 | 1.08e-6 | 3.58e-6 | 1.75e-6 |
| 5000 | ~0 | 4.0e-8 | 1.93e-6 | 4.00e-8 | 3.43e-6 | 1.11e-7 |
| 10000 | ~0 | 1.0e-8 | 1.01e-8 | 1.00e-8 | 3.26e-6 | 1.35e-8 |

("~0" means the floating-point floor has been reached, about 10⁻³⁵.)

Number of seeds (out of 10) on which Algorithm 2 is better:

| R | 10 | 20 | 50 | 100 | 200 | 500 | 1000 | 2000 | 5000 | 10000 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L_B = 1 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| L_B = 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 5 |
| L_B = 100 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |

The upper bounds of Theorems A and B hold in all 900 runs. Largest value/bound: 0.048 for PEARL and 0.80 for Algorithm 2 (τ = 1). For L_B = 10 and 100 the values for τ = 5 and 20 differ from those for τ = 1 by less than 1%; for L_B = 1 they differ by about 10% (full data in `results/e3b_pearl_quadratic_game.json`).

**Reading.**

1. The outcome depends on ℓ/μ relative to R, and the three levels are three regimes. ℓ/μ = 13: the game is not hard and PEARL wins outright from R = 50 on. ℓ/μ ≈ 1200 (the setting of the original paper): Algorithm 2 is better at every tested budget R ≤ 5000, by more than a factor 100 at R = 1000 and 2000, and the two tie at R = 10⁴. ℓ/μ ≈ 1.2×10⁵: within 10⁴ rounds PEARL makes almost no progress (the squared residual drops by 10%), while Algorithm 2 reduces it by a factor 270.
2. This is the picture of E2: the right end of the window is about 8 to 12 times ℓ/μ. For L_B = 10 it is near 10⁴; for L_B = 100 it lies far beyond 10⁴.
3. For R below a few multiples of √(ℓ/μ) the two methods are nearly identical (ratio close to 1), again as in E2.
4. The variation across seeds is very small; the range bands are barely visible in the figure. Averaging over M = 100 terms makes the games drawn by different seeds very similar. This experiment therefore covers little of the variability across games; see Section 9.

## 7. E3c: the finite-sum cocoercive operator of the Dual-OHM paper (μ = 0)

**Question.** Without strong monotonicity (hence without QSM), do the two upper bounds still hold? Which method is better?

**Model.** The operator of Experiment 2 of the Dual-OHM paper, d = 200, r = 199, n = 200, starting point s_0 ~ 10·N(0, I), read as a 4-player game (D6). Spectrum of H: smallest eigenvalue 0, smallest nonzero eigenvalue of order 10⁻⁷ (3.8×10⁻⁷ for seed 0), largest eigenvalue ℓ ≈ 0.019. The original paper uses step size 1 (from the crude bound ℓ ≤ 1); we use the exact ℓ, which gives a step size of about 52.

**Design.** As in E3b: 10 seeds, the same grid of R and the same τ.

**Results (median of y).**

![E3c](figures/e3c_finite_sum_cocoercive.png)

| R | PEARL, τ=1 | Algorithm 2, τ=1 | PEARL / Algorithm 2 | Algorithm 2: y·(R+1)² |
|---:|---:|---:|---:|---:|
| 10 | 3.98e-4 | 4.86e-3 | 0.084 | 0.589 |
| 100 | 1.42e-6 | 8.51e-5 | 0.016 | 0.868 |
| 1000 | 4.01e-9 | 9.59e-7 | 0.0042 | 0.961 |
| 10000 | 1.37e-11 | 9.92e-9 | 0.0014 | 0.992 |

Theorems A and B hold in all 300 runs (largest value/bound: 0.0017 for PEARL, 0.25 for Algorithm 2). Fitted slopes on log-log axes: about −2.5 for PEARL and about −1.9 for Algorithm 2. Algorithm 2 is not better on any of the 10 seeds at any R.

**Reading.**

1. Both upper bounds still hold when μ = 0. This is the main purpose of the experiment: our theorems do not need QSM, whereas the theorems of the PEARL paper do not apply to this example.
2. PEARL is better throughout on this example, and the gap widens with R. This agrees with what the Dual-OHM paper says about it: an ordinary, non-worst-case problem on which simple methods work well.
3. Why PEARL is so fast here: the eigenvalues of H are spread continuously from 10⁻⁷ to 0.019, and the initial error is roughly uniform over the eigendirections. In PEARL's residual, the direction with eigenvalue λ contributes λ²(1−λ/ℓ)^{2R}: directions with large λ decay fast, and directions with small λ contribute little to begin with. On this spectrum the sum behaves like R^{−2.5}, much faster than the 1/R upper bound and faster than the R⁻² of Algorithm 2. The hard games of E1 are hard because all of the error sits at the single most unfavourable scale λ ≈ ℓ/R. This paragraph explains an observation; the slope −2.5 is a fitted value, not a derived one.
4. For Algorithm 2, y·(R+1)² tends to 1, as in E2 and E3b: on a fixed affine game its squared residual is essentially ℓ²e₀²/(R+1)² whether the game is hard or easy. It does not exploit the fact that a game is easy. That is why it loses to PEARL on easy problems, and also why it wins on hard ones.

## 8. Analysis: what the results mean

**The conclusion first.** The results are meaningful, within a precisely stated scope: what we prove and verify is "better in the worst case", not "better in general". Algorithm 2 loses on E3c. That does not overturn the first statement; it shows that the second one is false, and we do not claim the second one.

### 8.1 Why each method wins somewhere

Algorithm 2 is designed against the worst case. On a fixed affine game and for large R its squared residual is about ℓ²e₀²/(R+1)² (y·(R+1)² tends to 1 in E2, E3b and E3c), whether the game is hard or easy. PEARL adapts to the game: fast on easy games, slow on hard ones.

Three regimes, three outcomes:

| Regime | Examples | Better method |
|:--|:--|:--|
| The game is hard for the given budget (ℓ/μ comparable to R or larger, or a game constructed to be worst-case) | E1; E3b with L_B = 10 (R ≤ 5000) and L_B = 100 | Algorithm 2, by up to several orders of magnitude |
| A fixed strongly monotone game with an ample budget (R beyond about 10 times ℓ/μ) | Right of the window in E2; E3b with L_B = 1 | PEARL; its linear rate wins in the end |
| A game whose spectrum is spread over many scales, with the initial error spread evenly | E3c | PEARL throughout, by a factor of 10 to 700 |

This is a feature shared by Halpern-type acceleration methods. On its Experiment 2 (our E3c) the Dual-OHM paper also reports that a plain method does better, and describes the problem as non-worst-case.

### 8.2 The value of the new method

1. **The worst-case communication complexity improves by an order.** Without assuming QSM (quasi-strong monotonicity), to bring the residual ‖F‖ down to ε, PEARL needs about 1/ε² rounds: Theorem A (upper bound for PEARL) gives a squared residual of at most const/R, and Theorem C (lower bound) shows there are games that really require this many. Algorithm 2 needs about 1/ε rounds, because Theorem B (upper bound for Algorithm 2) gives a squared residual of at most const/R². "The baseline's bound is tight and the new method's bound is strictly better" is a complete theoretical statement. E0 and E1 are its numerical evidence.
2. **It is better in practice when the communication budget is tight and the game is hard.** E3b uses the PEARL paper's own test game with its original parameters (ℓ/μ ≈ 1200), and Algorithm 2 is better at every budget R ≤ 5000, by up to a factor 165. Limited communication is the motivation of this line of work.
3. **Its guarantee does not depend on μ.** In practice μ is usually unknown. PEARL's behaviour depends on μ; the guarantee of Algorithm 2 does not.
4. **It costs very little.** Communication per round is unchanged, and each player stores one extra vector.

### 8.3 Weaknesses

- **It is not adaptive.** It loses on easy games, by a factor of 10 to 700 on E3c.
- **The total number of rounds R must be known in advance.** The weights depend on R and cannot be changed during the run.
- **Assumption B1 (each player's cost is quadratic in its own variable) is strong.** The PEARL paper does not need it.
- **Only the deterministic case is covered.**
- **The method itself has limited novelty.** Algorithm 2 applies Dual-OHM to the round operator. The technical contributions are the proof that the round operator is nonexpansive in a weighted norm (Property 2) and the lower-bound example (Theorem C).

### 8.4 Consequences for the paper

- State the main result as "the worst-case communication complexity improves from 1/ε² to 1/ε", not as "the new method is faster".
- Report all three regimes in the experiments, including the one where the method loses. The experiments section and the limitations paragraph of `paper/main.tex` are written this way, and the numbers they quote agree with `results/` in this folder.
- A direction that could strengthen the contribution, not yet verified: it is known in the literature that no method that only evaluates a nonexpansive operator can be faster than 1/N². If this lower bound carries over to the weighted norm and to the restriction B1, Algorithm 2 would be optimal in the number of rounds. This needs a separate check.

## 9. What these experiments show and what they do not

**What they show.**

- For τ > 1, Lemma 1, Property 2, Property 3, Theorem A, Theorem B, Proposition 4, Theorem C and Corollary 2 hold numerically on every tested instance.
- PEARL's 1/R is attained on the rotation family (with constant 1/e); Algorithm 2 achieves 1/R² on the same games.
- On a fixed game the advantage of Algorithm 2 is confined to a range of budgets whose right end is about 8 to 12 times ℓ/μ; on games with small ℓ/μ or a spread-out spectrum PEARL is better.
- τ has almost no effect on either method (deterministic case, ατ = 1/ℓ).

**What they do not show.**

- Numerical checks are not proofs. "The upper bound was never violated" holds for the tested instances only.
- "The right end is about 8 to 12 times ℓ/μ" is an empirical regularity read off three games (the two of E2 and E3b with L_B = 10). There is no theorem behind it.
- All examples are affine games (F = Hx + a). B1 allows the opponents' influence to be nonlinear; this case is checked only for Lemma 1, in C1′ of E0, and its convergence rate is not measured.
- Only the theoretical step size ατ = 1/ℓ is used. No comparison with tuned step sizes was made. Earlier experiments with Algorithm 1 suggested that Dual-OHM-type methods tolerate about twice the step size; this is not re-examined here.
- The 10 seeds of E3b produce very similar games (a consequence of averaging over M = 100 terms) and do not represent a wide variety of random games.
- In E3c, e₀ is the distance to the nearest equilibrium. A different equilibrium changes the normalization constant but not the ranking of the two methods.
- Whether 1/R² is the true worst case of Algorithm 2 is not answered here (the construction of Experiment 1 of the Dual-OHM paper could be used to test it; not done).
- The multi-scale game (E3a) was not run and is left for later discussion.

## 10. Files and reproduction

| File | Content |
|:--|:--|
| `core.py` | Game class, exact ℓ, three implementations of the round operator, PEARL, Algorithm 2, plot style |
| `e0_checks.py` | E0 |
| `e1_e2_rotation.py` | E1, E2 |
| `e3_paper_examples.py` | E3b, E3c |
| `run_all.sh` | Runs all of the above in order, about 3 minutes |
| `results/*.json` | All numbers of each experiment, including the raw results per seed |
| `results/run_log.txt` | Console output of the last full run |
| `figures/*.png` | The four figures (`paper/figures/` holds copies with the in-figure titles cropped) |

```
pip install -r requirements.txt
bash experiments/alg2_numerics/run_all.sh
```

Environment: Python 3, NumPy, Matplotlib.

## References

- [1] T. Yoon, S. Choudhury, N. Loizou. Multiplayer Federated Learning: Reaching Equilibrium with Less Communication. NeurIPS 2025. arXiv:2501.08263.
- [2] T. Yoon, N. Loizou. Direct Acceleration of Stochastic Root-Finding Without Variance Reduction and Regularization. arXiv:2608.12043, 2026.
