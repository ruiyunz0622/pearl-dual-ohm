# Talk notes

## 0. Title

I’m Ruiyun Zhang. I’ll talk about using Dual-OHM to speed up communication rounds in multiplayer federated learning.

## 1. Algorithm 2 and its worst-case guarantees

Each player takes local steps while keeping the other players fixed. PEARL takes the result of that round, while Algorithm 2 uses the difference between two round outputs. Without assuming strong monotonicity, we improve the worst-case squared residual from one over R to one over R squared, and Theorem C gives a different hard game for each R.

## 2. The local updates

The comment is right about where the rate comes from. In this step-size range, the distance we move in one round is between half and all of what a single step of size alpha times tau would give. At one local step we get Dual-OHM exactly, and with more steps the rate stays the same up to constants because the round map is still nonexpansive.

## 3. Two meanings of acceleration

First, can we reach the same accuracy in fewer rounds if we keep the number of local steps fixed? Second, can we save more rounds by increasing that number? Algorithm 2 improves the first guarantee, but the cap on alpha times tau leaves the second bound unchanged.

## 4a. No noise, strong monotonicity: the same speed

With one local step and the stated step size, PEARL’s contraction factor for squared distance is one minus mu over ell. Dual-OHM bounds the squared residual, and its decaying term has the same exponential scale. The other term depends on the number of steps we plan to take.

## 4b. A concern: Algorithm 2 combines outputs of the same round map

Both methods use the same round map, so combining its outputs need not change the exponential rate, and the bound still depends on the planned number of rounds. On this fixed game, Algorithm 2 leads for round budgets from 5 through 894, and PEARL pulls ahead after that. Algorithm 2 gives a finite-round guarantee without requiring strong monotonicity.

## 5. A communication gain needs a long round to be safe

Without noise, more local steps can save rounds if players can safely move farther before they communicate. With weak coupling, old opponent positions barely affect the gradient, and today we explore whether predicting those positions can also reduce the error. Local steps can average out random noise, but averaging alone cannot remove the bias from player drift.

## 6. What others have done

PEARL and Decoupled SGDA assume the opponents stand still, and their savings rely on noise or weak interaction. Cevher and Vũ prove a one-step prediction rule, Ghost tests several steps without a proof, and Luo and coauthors need extra work and two exchanges. If we take several local steps, how far ahead should we guess?

## 7. One family: where are the opponents frozen?

Suppose the opponent just moved from ten to fourteen. PEARL uses fourteen at every step, while full prediction goes straight to eighteen and stays there. In our reading of Ghost, we move the prediction before each step, so we use fifteen, sixteen, seventeen and eighteen.

## 8. Two experiments, one for each meaning of “acceleration”

We give each method its best tested step size and count rounds until the combined gradients shrink to one millionth of their starting size. First we hold the local step count fixed and make the players affect each other more strongly. Then we keep the same bowls with steep and flat directions and ask whether more local steps save rounds.

## 9. Experiment 1: guessing the opponents reduces rounds

We hold each player’s own curvature at one and take five local steps per round. As coupling goes from three to thirty, PEARL needs about a hundred times as many rounds, while Ghost grows much more slowly and full prediction stays near fifty at strong coupling. On the PEARL paper’s five-player quadratic game, full prediction cuts the count from 26,268 to 559 rounds, again with five local steps.

## 10. Experiment 2: more local steps reduce rounds further

Each player has ten variables, with curvatures from one to a hundred and coupling strengths from one to ten. We keep the game fixed and change only the number of local steps. Going from one to five helps every method, but going from five to twenty saves Ghost just two more rounds and the other methods none.

## 11. Limitations and plan for the final paper

We tested only quadratics, used one random draw for each of two games, and still lack a convergence proof for full prediction with local steps. For the final paper, we plan to test more random games and a non-quadratic game, prove convergence for self-quadratic games with an explicit condition on the local step count, and combine PEARL and Dual-OHM with noisy gradients. Algorithm 2 remains our result without strong monotonicity.

## Backup 1. Local gradient work in G3

Each player takes one gradient step per local update, so the work is the round count times the number of local steps. With the relaxed limit, full prediction takes 185, 265 and 1,080 gradient steps as the local budget grows.

## Backup 2. Original G3 and G4 searches

This table uses the original step limit, so the G3 counts differ from the relaxed search in the main talk. A star means the largest step we allowed was still stable.

## Backup 3. Rounds on the PEARL quadratic game (G4)

Compare methods across a single row to hold the local step count fixed. The constant rule at 0.8 takes the fewest rounds in each row.

## Backup 4. How far can each player safely move?

Here the only thing that matters about the guesses is their average. Ghost approaches half a move as we take more steps, while full prediction always guesses one whole move. The table rounds the limits, so use the strict inequality for an exact check.

## Backup 5. How we counted rounds

We tried 82 step sizes for each comparison and allowed up to 200,000 rounds per trial. We relaxed the step limit only for the bowl game, and an independent implementation matched all 90 successful runs in the original search. At twenty local steps on the PEARL game, the exact counts are 26,268 and 556.

## Backup 6. Two players chasing each other

Ghost’s safe limit falls from 0.58 to 0.30 as we go from one to twenty local steps. Full prediction keeps the same limit, while PEARL has no safe positive move in this game.

## Backup 7. Contractive maps

My reading of Park and Ryu is that for a fixed contraction factor, Picard iteration matches the exponent. I still need to confirm that interpretation.

## Backup 8. Stochastic setting

More local steps reduce part of the noise term in the PEARL bound. With a fixed batch, S-Dual-OHM keeps its one-over-N-squared term alongside a noise floor.
