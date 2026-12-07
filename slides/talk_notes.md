# Talk notes

## 0. Title

I’m Ruiyun Zhang. I’ll talk about using Dual-OHM to speed up communication rounds in multiplayer federated learning.

## 1. Algorithm 2 and its worst-case guarantees

Each player takes local steps while keeping the other players fixed. PEARL takes the result of that round, while Algorithm 2 uses the difference between two round outputs. Without assuming strong monotonicity, we improve the worst-case squared residual from one over R to one over R squared, and Theorem C gives a different hard game for each R.

## 2. The local updates

The comment is right about where the rate comes from. In this step-size range, the distance we move in one round is between half and all of what a single step of size alpha times tau would give. At one local step we get Dual-OHM exactly, and with more steps the rate stays the same up to constants because the round map is still nonexpansive.

## 3. Two meanings of acceleration

First, can we reach the same accuracy in fewer rounds if we keep the number of local steps fixed? Second, can we save more rounds by increasing that number? Algorithm 2 improves the first guarantee, but the cap on alpha times tau leaves the second bound unchanged.

## 4a. Can PEARL and Dual-OHM combine their gains with noise?

More local steps reduce part of PEARL’s noise term. With a fixed batch, Dual-OHM keeps its one-over-N-squared term alongside a noise floor. Can we combine those two gains?

## 4b. Without noise: the same speed

The first term depends on the planned run length, the second shrinks as we run, and the last disappears without noise. Under strong monotonicity, the shrinking term has the same exponential scale as PEARL, so this bound gives Algorithm 2 no faster rate. On the right, PEARL eventually overtakes Algorithm 2 in this game.

## 5. A communication gain needs a long round to be safe

Without noise, more local steps can save rounds if players can safely move farther before they communicate. With weak coupling, old opponent positions barely affect the gradient, and today we explore whether predicting those positions can also reduce the error. Local steps can average out random noise, but averaging alone cannot remove the bias from player drift.

## 6. What others have done

PEARL and Decoupled SGDA assume the opponents stand still, and their savings rely on noise or weak interaction. Cevher and Vũ prove a one-step prediction rule, Ghost tests several steps without a proof, and Luo and coauthors need extra work and two exchanges. If we take several local steps, how far ahead should we guess?

## 7. One family: where are the opponents frozen?

Suppose the opponent just moved from ten to fourteen. PEARL uses fourteen at every step, while full prediction goes straight to eighteen and stays there. In our reading of Ghost, we move the prediction before each step, so we use fifteen, sixteen, seventeen and eighteen.

## 8. Two experiments, one for each meaning of “acceleration”

We give each method its best tested step size and count rounds until the combined gradients shrink to one millionth of their starting size. First we hold the local step count fixed and make the players affect each other more strongly. Then we keep the same bowls with steep and flat directions and ask whether more local steps save rounds.

## 9. Experiment 1: guessing the opponents reduces rounds

In the first panel, raising coupling from three to thirty costs PEARL about 95 times as many rounds, while full prediction needs about a quarter more. At the strongest coupling, more steps slow Ghost down, while full prediction stays near 50 rounds. On the PEARL paper’s game with twenty local steps, full prediction cuts the count from about 26,270 to 556.

## 10. Experiment 2: more local steps reduce rounds further

Going from one to five local steps saves rounds for every method. Going from five to twenty saves Ghost just two more rounds, and the other methods save none. Ghost beats full prediction at five and twenty steps here, so no single rule wins everywhere.

## 11. Limits and questions

We tested only quadratics, used one draw each for G3 and G4, and followed our reading of Ghost without a general proof for these rules. Should we look for a Dual-OHM gain with noisy gradients or without strong monotonicity? For the paper due on the 15th, should we pursue opponent prediction or keep it for discussion, and what class of games would you accept?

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
